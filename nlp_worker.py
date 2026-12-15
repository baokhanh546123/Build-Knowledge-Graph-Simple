import argparse
import os
import sys
import traceback

from pyspark.ml import Pipeline
from pyspark.sql import SparkSession
from sparknlp.base import DocumentAssembler
from sparknlp.annotator import (
    NerConverter,
    NerDLModel,
    SentenceDetector,
    Tokenizer,
    WordEmbeddingsModel,
)

SPARK_NLP_PACKAGE = "com.johnsnowlabs.nlp:spark-nlp-spark400_2.13:7.0.2"

LABEL_TO_COARSE = {
    "PERSON": "PER", "PER": "PER",
    "ORG": "ORG",
    "GPE": "LOC", "LOC": "LOC", "FAC": "LOC",
    "NORP": "MISC", "EVENT": "MISC", "LANGUAGE": "MISC",
    "WORK_OF_ART": "MISC", "PRODUCT": "MISC", "LAW": "MISC", "MISC": "MISC",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--driver-memory", default="6g")
    parser.add_argument("--embeddings-model", default="glove_100d")
    parser.add_argument("--ner-model", default="onto_100")
    parser.add_argument("--save-tokens", action="store_true")
    return parser.parse_args(argv)


def start_spark(driver_memory):
    return (
        SparkSession.builder.appName("eskg-nlp-worker")
        .master("local[*]")
        .config("spark.driver.memory", driver_memory)
        .config("spark.driver.maxResultSize", "0")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.kryoserializer.buffer.max", "2000M")
        .config("spark.jars.packages", SPARK_NLP_PACKAGE)
        .config("spark.sql.ansi.enabled", "false")
        .getOrCreate()
    )


def build_pipeline(embeddings_model, ner_model):
    document_assembler = (
        DocumentAssembler()
        .setInputCol("clean_content")
        .setOutputCol("document")
    )
    sentence_detector = (
        SentenceDetector()
        .setInputCols(["document"])
        .setOutputCol("sentence")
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
    ner_tagger = (
        NerDLModel.pretrained(ner_model, "en")
        .setInputCols(["sentence", "token", "embeddings"])
        .setOutputCol("ner")
        .setIncludeConfidence(True)
    )
    ner_converter = (
        NerConverter()
        .setInputCols(["sentence", "token", "ner"])
        .setOutputCol("ner_chunk")
        .setWhiteList(list(LABEL_TO_COARSE.keys()))
    )

    return Pipeline(
        stages=[
            document_assembler,
            sentence_detector,
            tokenizer,
            embeddings,
            ner_tagger,
            ner_converter,
        ]
    )


def chunk_confidence_expression():
    inside = (
        "filter(ner, n -> n.begin >= c.begin AND n.end <= c.end "
        "AND n.metadata['confidence'] IS NOT NULL)"
    )
    token_mean = (
        f"aggregate({inside}, "
        "named_struct('s', cast(0.0 as double), 'n', cast(0 as bigint)), "
        "(acc, n) -> named_struct("
        "'s', acc.s + cast(n.metadata['confidence'] as double), "
        "'n', acc.n + 1), "
        "acc -> if(acc.n = 0, cast(null as double), acc.s / acc.n))"
    )
    return f"coalesce(cast(c.metadata['confidence'] as double), {token_mean})"

def label_map_expression():
    pairs = ", ".join(f"'{k}', '{v}'" for k, v in LABEL_TO_COARSE.items())
    return f"element_at(map({pairs}), c.metadata['entity'])"
    
def annotations_to_structs(df, save_tokens):
    from pyspark.sql import functions as F

    sentences = F.transform(
        F.col("sentence"),
        lambda annotation: F.struct(
            annotation["metadata"]["sentence"].cast("int").alias("sentence_id"),
            annotation["begin"].cast("int").alias("begin"),
            annotation["end"].cast("int").alias("end"),
            annotation["result"].alias("text"),
        ),
    )

    mentions = F.expr(
        "transform(ner_chunk, c -> named_struct("
        "'text', c.result, "
        "'begin', cast(c.begin as int), "
        "'end', cast(c.end as int), "
        "'label', c.metadata['entity'], "
        f"'label', {label_map_expression()}, "
        "'sentence_id', cast(c.metadata['sentence'] as int), "
        f"'confidence', {chunk_confidence_expression()}))"
    )

    columns = [
        F.col("document_id").cast("string").alias("document_id"),
        sentences.alias("sentences"),
        mentions.alias("mentions"),
    ]

    if save_tokens:
        tokens = F.transform(
            F.col("token"),
            lambda annotation: F.struct(
                annotation["metadata"]["sentence"].cast("int").alias("sentence_id"),
                annotation["begin"].cast("int").alias("begin"),
                annotation["end"].cast("int").alias("end"),
                annotation["result"].alias("text"),
            ),
        )
        columns.append(tokens.alias("tokens"))

    return df.select(*columns)

def run(args):
    from pyspark.sql import functions as F

    spark = start_spark(args.driver_memory)
    try:
        documents = spark.read.parquet(args.input)
        required_columns = {"document_id", "clean_content"}
        missing_columns = required_columns - set(documents.columns)
        if missing_columns:
            raise ValueError(
                "NLP batch input is missing columns: "
                + ", ".join(sorted(missing_columns))
            )

        documents = (
            documents
            .select(
                F.col("document_id").cast("string").alias("document_id"),
                F.col("clean_content").cast("string").alias("clean_content"),
            )
            .filter(
                F.col("document_id").isNotNull()
                & (F.length(F.trim(F.col("document_id"))) > 0)
                & F.col("clean_content").isNotNull()
            )
        )

        if not documents.take(1):
            raise ValueError(f"Empty NLP input after validation: {args.input}")
        documents = documents.repartition(max(2, os.cpu_count() or 2))
        pipeline = build_pipeline(
            embeddings_model=args.embeddings_model,
            ner_model=args.ner_model,
        )
        model = pipeline.fit(documents.limit(1))
        transformed = model.transform(documents)
        structured = annotations_to_structs(transformed, args.save_tokens)

        structured.write.mode("overwrite").parquet(args.output)

    finally:
        try:
            spark.stop()
        except Exception:
            traceback.print_exc()


def main(argv=None):
    args = parse_args(argv)
    exit_code = 0
    try:
        run(args)
    except BaseException:
        traceback.print_exc()
        exit_code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()

