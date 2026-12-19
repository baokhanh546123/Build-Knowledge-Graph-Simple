#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
from bisect import bisect_right
import gc
import logging
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import sparknlp
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql import types as T
from sparknlp.annotator import (
    DependencyParserModel,
    NerConverter,
    NerDLModel,
    PerceptronModel,
    SentenceDetector,
    Tokenizer,
    WordEmbeddingsModel,
)
from sparknlp.base import DocumentAssembler, Pipeline

LOGGER = logging.getLogger("eskg.nlp_worker")

OUTPUT_SCHEMA = T.StructType(
    [
        T.StructField("document_id", T.StringType(), nullable=False),
        T.StructField(
            "sentences",
            T.ArrayType(
                T.StructType(
                    [
                        T.StructField("sentence_id", T.IntegerType()),
                        T.StructField("begin", T.IntegerType()),
                        T.StructField("end", T.IntegerType()),
                        T.StructField("text", T.StringType()),
                    ]
                )
            ),
        ),
        T.StructField(
            "mentions",
            T.ArrayType(
                T.StructType(
                    [
                        T.StructField("sentence_id", T.IntegerType()),
                        T.StructField("begin", T.IntegerType()),
                        T.StructField("end", T.IntegerType()),
                        T.StructField("text", T.StringType()),
                        T.StructField("label", T.StringType()),
                        T.StructField("confidence", T.DoubleType()),
                        T.StructField("token_indices", T.ArrayType(T.IntegerType())),
                    ]
                )
            ),
        ),
        T.StructField(
            "tokens",
            T.ArrayType(
                T.StructType(
                    [
                        T.StructField("sentence_id", T.IntegerType()),
                        T.StructField("token_idx", T.IntegerType()),
                        T.StructField("begin", T.IntegerType()),
                        T.StructField("end", T.IntegerType()),
                        T.StructField("text", T.StringType()),
                        T.StructField("pos", T.StringType()),
                        T.StructField("head", T.IntegerType()),
                    ]
                )
            ),
        ),
    ]
)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ESKG Isolated Spark-NLP Worker")
    parser.add_argument("--input", required=True, help="Input parquet directory path")
    parser.add_argument("--output", required=True, help="Output parquet directory path")
    parser.add_argument("--driver-memory", default="6g", help="Spark driver memory")
    parser.add_argument("--cores", default="2", help="Number of local Spark cores")
    parser.add_argument("--embeddings-model", default="glove_100d", help="Spark-NLP embeddings model")
    parser.add_argument("--ner-model", default="onto_100", help="Spark-NLP NER model")
    parser.add_argument("--pos-model", default="pos_anc", help="Spark-NLP POS tagger model")
    parser.add_argument("--dep-model", default="dependency_conllu", help="Spark-NLP dependency parser model")
    return parser.parse_args(argv)

def get_hardware_profiles() -> Dict[str, Any]:
    try:
        cpu_count = os.process_cpu_count() or os.cpu_count() or 1
    except AttributeError:
        cpu_count = os.cpu_count() or 1

    cpu_count = max(1, cpu_count)

    gpu_available = False
    gpu_memory_gb = 0.0

    try:
        import torch

        if torch.cuda.is_available():
            gpu_available = True
            gpu_memory_gb = (
                torch.cuda.get_device_properties(0).total_memory
                / (1024 ** 3)
            )
    except (ImportError, RuntimeError, Exception):
        gpu_available = False

    profiles = {
        "cpu": {
            "gpu": False,
            "cores": max(1, cpu_count - 1),
            "ner_batch_size": 8,
            "sentence_max_length": 1500,
            "arrow_batch_size": 16,
            "partitions": max(2, cpu_count * 2),
            "sentence_batch_target": 128,
        },
        "gpu": {
            "gpu": True,
            "cores": min(cpu_count, 2),
            "ner_batch_size": 16,
            "sentence_max_length": 2000,
            "arrow_batch_size": 32,
            "partitions": 2,
            "sentence_batch_target": 256,
        },
    }

    if gpu_memory_gb >= 16:
        profiles["gpu"].update({
            "ner_batch_size": 24,
            "sentence_max_length": 2500,
            "arrow_batch_size": 48,
            "sentence_batch_target": 384,
        })
    elif gpu_memory_gb >= 8:
        profiles["gpu"].update({
            "ner_batch_size": 16,
            "sentence_max_length": 2000,
            "arrow_batch_size": 32,
            "sentence_batch_target": 256,
        })
    else:
        profiles["gpu"].update({
            "ner_batch_size": 8,
            "sentence_max_length": 1500,
            "arrow_batch_size": 16,
            "sentence_batch_target": 128,
        })

    selected = "gpu" if gpu_available else "cpu"

    return {
        "cpu_count": cpu_count,
        "gpu_available": gpu_available,
        "gpu_memory_gb": round(gpu_memory_gb, 2),
        "profiles": profiles,
        "selected": selected,
        "active": profiles[selected],
    }
    
def start_worker_spark(
    driver_memory: str,
    config: Dict[str, Any],
) -> SparkSession:
    os.environ.pop("PYSPARK_SUBMIT_ARGS", None)

    params = {
        "spark.master": f"local[{config['cores']}]",
        "spark.app.name": "ESKG-NLP-Worker",
        "spark.ui.enabled": "false",
        "spark.sql.execution.arrow.pyspark.enabled": "true",
        "spark.sql.execution.arrow.maxRecordsPerBatch": str(
            config["arrow_batch_size"]
        ),
        "spark.sql.shuffle.partitions": str(config["partitions"]),
        "spark.default.parallelism": str(config["partitions"]),
    }

    LOGGER.info(
        "Hardware profile: GPU=%s | Cores=%s | NER batch=%s | "
        "MaxLength=%s | Arrow=%s | Partitions=%s",
        config["gpu"],
        config["cores"],
        config["ner_batch_size"],
        config["sentence_max_length"],
        config["arrow_batch_size"],
        config["partitions"],
    )

    return sparknlp.start(
        gpu=config["gpu"],
        memory=driver_memory,
        params=params,
    )


def build_nlp_pipeline(
    embeddings_model: str,
    ner_model: str,
    pos_model: str,
    dep_model: str,
    config: Dict[str, Any],
) -> Pipeline:
    
    document = (
        DocumentAssembler()
        .setInputCol("clean_content")
        .setOutputCol("document")
        .setCleanupMode("disabled")
    )

    sentence = (
        SentenceDetector()
        .setInputCols(["document"])
        .setOutputCol("sentence")
        .setMaxLength(config["sentence_max_length"])
        .setExplodeSentences(False)
    )

    tokenizer = (
        Tokenizer()
        .setInputCols(["sentence"])
        .setOutputCol("token")
    )

    embeddings = (
        WordEmbeddingsModel.pretrained(embeddings_model, "en")
        .setInputCols(["sentence", "token"])
        .setOutputCol("embeddings")
    )
    
    ner = (
        NerDLModel.pretrained(ner_model, "en")
        .setInputCols(["sentence", "token", "embeddings"])
        .setOutputCol("ner")
        .setBatchSize(config["ner_batch_size"])
        .setIncludeConfidence(True)
    )

    ner_converter = (
        NerConverter()
        .setInputCols(["sentence", "token", "ner"])
        .setOutputCol("entities")
    )

    pos = (
        PerceptronModel.pretrained(pos_model, "en")
        .setInputCols(["sentence", "token"])
        .setOutputCol("pos")
    )

    dep = (
        DependencyParserModel.pretrained(dep_model, "en")
        .setInputCols(["sentence", "pos", "token"])
        .setOutputCol("dependency")
    )

    return Pipeline(stages=[document, sentence, tokenizer, embeddings, ner, ner_converter, pos, dep])


def _as_list(val: Any) -> List[Any]:
    if val is None:
        return []
    if hasattr(val, "tolist"):
        return val.tolist()
    try:
        return list(val)
    except Exception:
        return []


def _safe_get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    try:
        if isinstance(obj, dict):
            return obj.get(key, default)
        if hasattr(obj, "__fields__") and key in obj.__fields__:
            return obj[key]
        return getattr(obj, key, default)
    except Exception:
        return default


def _to_dict(meta: Any) -> Dict[str, Any]:
    """Chuyển đổi an toàn metadata từ dict hoặc list/ndarray các tuple (k, v) của PyArrow."""
    if meta is None:
        return {}
    if isinstance(meta, dict):
        return meta
    try:
        return dict(meta)
    except Exception:
        return {}


def _extract_doc_annotations(
    doc_id: str,
    sent_annots: Any,
    tok_annots: Any,
    pos_annots: Any,
    dep_annots: Any,
    ent_annots: Any,
) -> Dict[str, Any]:
    sentences_out: List[Dict[str, Any]] = []
    sent_spans: List[Tuple[int, int, int]] = []
    sent_begins: List[int] = []

    try:
        for idx, s in enumerate(_as_list(sent_annots)):
            s_begin = int(_safe_get(s, "begin", 0) or 0)
            s_end = int(_safe_get(s, "end", 0) or 0)
            text = str(_safe_get(s, "result", "") or "")
            sentences_out.append({
                "sentence_id": idx,
                "begin": s_begin,
                "end": s_end,
                "text": text,
            })
            sent_spans.append((idx, s_begin, s_end))
            sent_begins.append(s_begin)
    except Exception as e:
        LOGGER.warning("Failed parsing sentences for doc_id=%s: %s", doc_id, e)

    def locate_sentence(begin: int, end: int) -> int:
        if not sent_spans:
            return 0
        pos_idx = bisect_right(sent_begins, begin) - 1
        if 0 <= pos_idx < len(sent_spans):
            sid, sb, se = sent_spans[pos_idx]
            if begin <= se and end >= sb:
                return sid
        for sid, sb, se in sent_spans:
            if begin <= se and end >= sb:
                return sid
        return 0

    tokens_by_sent: Dict[int, List[Dict[str, Any]]] = {}
    tok_list = _as_list(tok_annots)
    pos_list = _as_list(pos_annots)
    dep_list = _as_list(dep_annots)

    if len(tok_list) != len(pos_list) or len(tok_list) != len(dep_list):
        LOGGER.warning(
            "Length mismatch doc_id=%s: tok=%d pos=%d dep=%d",
            doc_id, len(tok_list), len(pos_list), len(dep_list),
        )

    for i, t in enumerate(tok_list):
        try:
            if t is None:
                continue

            t_begin = int(_safe_get(t, "begin", 0) or 0)
            t_end = int(_safe_get(t, "end", 0) or 0)
            meta = _to_dict(_safe_get(t, "metadata"))

            raw_sid = meta.get("sentence")
            sid = int(raw_sid) if raw_sid is not None and str(raw_sid).isdigit() else locate_sentence(t_begin, t_end)

            pos_tag = ""
            if i < len(pos_list) and pos_list[i] is not None:
                pos_tag = str(_safe_get(pos_list[i], "result", "") or "")

            raw_head = 0
            if i < len(dep_list) and dep_list[i] is not None:
                d_meta = _to_dict(_safe_get(dep_list[i], "metadata"))
                head_str = d_meta.get("head")
                if head_str is not None:
                    try:
                        raw_head = int(head_str)
                    except (ValueError, TypeError):
                        raw_head = 0

            sent_bucket = tokens_by_sent.setdefault(sid, [])
            token_idx = len(sent_bucket) + 1
            sent_bucket.append({
                "sentence_id": sid,
                "token_idx": token_idx,
                "begin": t_begin,
                "end": t_end,
                "text": str(_safe_get(t, "result", "") or ""),
                "pos": pos_tag,
                "head": max(0, raw_head),
            })
        except Exception as e:
            LOGGER.warning("Token error at idx=%d doc_id=%s: %s", i, doc_id, e)
            continue

    tokens_out: List[Dict[str, Any]] = []
    for sid in sorted(tokens_by_sent):
        tokens_out.extend(tokens_by_sent[sid])

    mentions_out: List[Dict[str, Any]] = []
    for ent in _as_list(ent_annots):
        try:
            e_begin = int(_safe_get(ent, "begin", 0) or 0)
            e_end = int(_safe_get(ent, "end", 0) or 0)
            e_text = str(_safe_get(ent, "result", "") or "")
            e_meta = _to_dict(_safe_get(ent, "metadata"))

            label = str(e_meta.get("entity") or "")
            if not e_text.strip() or not label:
                continue

            raw_sid = e_meta.get("sentence")
            sid = int(raw_sid) if raw_sid is not None and str(raw_sid).isdigit() else locate_sentence(e_begin, e_end)

            conf_val: Optional[float] = None
            raw_conf = e_meta.get("confidence")
            if raw_conf is not None:
                try:
                    parsed_conf = float(raw_conf)
                    if parsed_conf == parsed_conf:
                        conf_val = parsed_conf
                except (ValueError, TypeError):
                    conf_val = None

            matched_indices = [
                tok["token_idx"]
                for tok in tokens_by_sent.get(sid, ())
                if tok["begin"] <= e_end and tok["end"] >= e_begin
            ]

            mentions_out.append({
                "sentence_id": sid,
                "begin": e_begin,
                "end": e_end,
                "text": e_text,
                "label": label,
                "confidence": conf_val,
                "token_indices": matched_indices,
            })
        except Exception as e:
            LOGGER.warning("Entity error doc_id=%s: %s", doc_id, e)
            continue

    return {
        "document_id": doc_id,
        "sentences": sentences_out,
        "mentions": mentions_out,
        "tokens": tokens_out,
    }


def transform_partition(iterator):
    for pdf in iterator:
        if pdf is None or len(pdf) == 0:
            yield pd.DataFrame(columns=["document_id", "sentences", "mentions", "tokens"])
            continue

        records = []
        for doc_id, s, t, p, d, e in zip(
            pdf["document_id"],
            pdf["sent_annots"],
            pdf["tok_annots"],
            pdf["pos_annots"],
            pdf["dep_annots"],
            pdf["ent_annots"],
        ):
            try:
                rec = _extract_doc_annotations(doc_id, s, t, p, d, e)
                records.append(rec)
            except Exception as ex:
                LOGGER.error("Failed document_id=%s in partition: %s", doc_id, ex, exc_info=True)
                records.append({
                    "document_id": str(doc_id) if doc_id is not None else "unknown",
                    "sentences": [],
                    "mentions": [],
                    "tokens": [],
                })

        if records:
            yield pd.DataFrame(records)
        else:
            yield pd.DataFrame(columns=["document_id", "sentences", "mentions", "tokens"])


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )
    args = parse_args(argv)
    LOGGER.info("Starting NLP worker: input=%s output=%s", args.input, args.output)

    spark: Optional[SparkSession] = None
    try:
        hardware = get_hardware_profiles()
        config = hardware["active"]
        LOGGER.info(
            "Hardware detection: CPU=%s | GPU=%s | GPU memory=%s GB | Profile=%s",
            hardware["cpu_count"],
            hardware["gpu_available"],
            hardware["gpu_memory_gb"],
            hardware["selected"],
        )
        spark = start_worker_spark(args.driver_memory, config)
        raw_df = (
            spark.read.parquet(args.input)
            .select(
                F.col("document_id").cast("string").alias("document_id"),
                F.substring(F.col("clean_content").cast("string"), 1, 35000).alias("clean_content"),
            )
            .repartition(config["partitions"])
        )

        pipeline = build_nlp_pipeline(
            embeddings_model=args.embeddings_model,
            ner_model=args.ner_model,
            pos_model=args.pos_model,
            dep_model=args.dep_model,
            config=config,
        )
        model = pipeline.fit(raw_df.limit(1))
        annotated = model.transform(raw_df).select(
            "document_id",
            F.col("sentence").alias("sent_annots"),
            F.col("token").alias("tok_annots"),
            F.col("pos").alias("pos_annots"),
            F.col("dependency").alias("dep_annots"),
            F.col("entities").alias("ent_annots"),
        )

        # Sử dụng trực tiếp hàm transform_partition cấp module đã có try/except an toàn
        result_df = annotated.mapInPandas(transform_partition, schema=OUTPUT_SCHEMA)
        result_df.write.mode("overwrite").parquet(args.output)
        LOGGER.info("NLP worker completed successfully -> %s", args.output)
        return 0
    except Exception:
        LOGGER.exception("NLP worker failed")
        return 1
    finally:
        if spark is not None:
            try:
                spark.stop()
            except Exception:
                pass
        gc.collect()


if __name__ == "__main__":
    sys.exit(main())
