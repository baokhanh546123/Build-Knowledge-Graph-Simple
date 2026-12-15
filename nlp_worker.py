
from __future__ import annotations

import argparse
import gc
import logging
import os
import sys
from typing import Any, Dict, List, Optional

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


def start_worker_spark(driver_memory: str, cores: str) -> SparkSession:
    os.environ.pop("PYSPARK_SUBMIT_ARGS", None)
    try:
        import torch
        use_gpu = torch.cuda.is_available()
    except ImportError:
        use_gpu = False

    # Tìm trực tiếp file JAR đi kèm trong gói pip spark-nlp (tránh lỗi sai tên Maven artifact)
    sparknlp_dir = os.path.dirname(sparknlp.__file__)
    local_jars = []
    for root, _, files in os.walk(sparknlp_dir):
        for fname in files:
            if fname.endswith(".jar"):
                local_jars.append(os.path.join(root, fname))

    builder = (
        SparkSession.builder
        .appName("ESKG-NLP-Worker")
        .master(f"local[{cores}]")
        .config("spark.driver.memory", driver_memory)
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.kryoserializer.buffer.max", "2000M")
        .config("spark.driver.maxResultSize", "0")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.execution.arrow.pyspark.enabled", "true")
        .config("spark.sql.execution.arrow.maxRecordsPerBatch", "256")
    )

    if local_jars:
        builder = builder.config("spark.jars", ",".join(local_jars))
    else:
        nlp_version = sparknlp.version()
        maven_pkg = (
            f"com.johnsnowlabs.nlp:spark-nlp-gpu-spark40_2.13:{nlp_version}"
            if use_gpu
            else f"com.johnsnowlabs.nlp:spark-nlp-spark40_2.13:{nlp_version}"
        )
        builder = builder.config("spark.jars.packages", maven_pkg)

    return builder.getOrCreate()
def build_nlp_pipeline(
    embeddings_model: str,
    ner_model: str,
    pos_model: str,
    dep_model: str,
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


def _extract_doc_annotations(
    doc_id: str,
    sent_annots: List[Any],
    tok_annots: List[Any],
    pos_annots: List[Any],
    dep_annots: List[Any],
    ent_annots: List[Any],
) -> Dict[str, Any]:
    sentences_out: List[Dict[str, Any]] = []
    sent_spans: List[tuple] = []

    for idx, s in enumerate(sent_annots or []):
        s_begin = int(s["begin"])
        s_end = int(s["end"])
        sentences_out.append(
            {
                "sentence_id": idx,
                "begin": s_begin,
                "end": s_end,
                "text": str(s["result"] or ""),
            }
        )
        sent_spans.append((idx, s_begin, s_end))

    def locate_sentence(begin: int, end: int) -> int:
        for sid, sb, se in sent_spans:
            if begin >= sb and end <= se:
                return sid
        for sid, sb, se in sent_spans:
            if begin <= se and end >= sb:
                return sid
        return 0

    # Gom token theo từng câu và đánh số token_idx 1-based theo chuẩn CoNLL-U
    # để khớp với _build_sentence_dep_graph (head > 0 trỏ tới token_idx, 0 là ROOT)
    tokens_by_sent: Dict[int, List[Dict[str, Any]]] = {}
    tok_list = tok_annots or []
    pos_list = pos_annots or []
    dep_list = dep_annots or []

    for i, t in enumerate(tok_list):
        t_begin = int(t["begin"])
        t_end = int(t["end"])
        meta = t["metadata"] or {}
        raw_sid = meta.get("sentence")
        sid = int(raw_sid) if raw_sid is not None and str(raw_sid).isdigit() else locate_sentence(t_begin, t_end)

        pos_tag = str(pos_list[i]["result"]) if i < len(pos_list) and pos_list[i]["result"] else ""
        raw_head = 0
        if i < len(dep_list):
            d_meta = dep_list[i]["metadata"] or {}
            head_str = d_meta.get("head")
            if head_str is not None:
                try:
                    raw_head = int(head_str)
                except ValueError:
                    raw_head = 0

        sent_bucket = tokens_by_sent.setdefault(sid, [])
        token_idx = len(sent_bucket) + 1  # 1-based index trong câu
        sent_bucket.append(
            {
                "sentence_id": sid,
                "token_idx": token_idx,
                "begin": t_begin,
                "end": t_end,
                "text": str(t["result"] or ""),
                "pos": pos_tag,
                "head": max(0, raw_head),
            }
        )

    tokens_out: List[Dict[str, Any]] = []
    for sid in sorted(tokens_by_sent):
        tokens_out.extend(tokens_by_sent[sid])

    # Trích xuất mentions và ánh xạ sang token_indices trong câu tương ứng
    mentions_out: List[Dict[str, Any]] = []
    for ent in ent_annots or []:
        e_begin = int(ent["begin"])
        e_end = int(ent["end"])
        e_text = str(ent["result"] or "")
        e_meta = ent["metadata"] or {}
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
                if parsed_conf == parsed_conf:  # Loại bỏ NaN
                    conf_val = parsed_conf
            except ValueError:
                conf_val = None

        matched_indices = [
            tok["token_idx"]
            for tok in tokens_by_sent.get(sid, ())
            if tok["begin"] <= e_end and tok["end"] >= e_begin
        ]

        mentions_out.append(
            {
                "sentence_id": sid,
                "begin": e_begin,
                "end": e_end,
                "text": e_text,
                "label": label,
                "confidence": conf_val,
                "token_indices": matched_indices,
            }
        )

    return {
        "document_id": doc_id,
        "sentences": sentences_out,
        "mentions": mentions_out,
        "tokens": tokens_out,
    }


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
        spark = start_worker_spark(args.driver_memory, args.cores)
        raw_df = spark.read.parquet(args.input).select(
            F.col("document_id").cast("string").alias("document_id"),
            F.col("clean_content").cast("string").alias("clean_content"),
        )

        pipeline = build_nlp_pipeline(
            embeddings_model=args.embeddings_model,
            ner_model=args.ner_model,
            pos_model=args.pos_model,
            dep_model=args.dep_model,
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

        def transform_partition(iterator):
            for pdf in iterator:
                records = [
                    _extract_doc_annotations(doc_id, s, t, p, d, e)
                    for doc_id, s, t, p, d, e in zip(
                        pdf["document_id"],
                        pdf["sent_annots"],
                        pdf["tok_annots"],
                        pdf["pos_annots"],
                        pdf["dep_annots"],
                        pdf["ent_annots"],
                    )
                ]
                if records:
                    yield pd.DataFrame(records)
                else:
                    yield pd.DataFrame(columns=["document_id", "sentences", "mentions", "tokens"])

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
