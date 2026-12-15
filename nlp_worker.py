import argparse
import os
import sys
import traceback

SPARKNLP_PACKAGE = "com.johnsnowlabs.nlp:spark-nlp-spark400_2.13:7.0.2"


def parse_args():
    parser = argparse.ArgumentParser(description="ESKG NLP worker: one batch, one process")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--driver-memory", default="5g")
    parser.add_argument("--embeddings-model", default="glove_100d")
    parser.add_argument("--ner-model", default="ner_dl")
    parser.add_argument("--save-tokens", action="store_true")
    return parser.parse_args()


def start_spark(driver_memory):
    os.environ["PYSPARK_SUBMIT_ARGS"] = (
        f"--driver-memory {driver_memory} "
        f"--packages {SPARKNLP_PACKAGE} "
        "pyspark-shell"
    )

    from pyspark.sql import SparkSession

    return (
        SparkSession.builder
        .appName("eskg-nlp-worker")
        .master("local[*]")
        .config("spark.driver.memory", driver_memory)
        .config("spark.driver.maxResultSize", "512m")
        .config("spark.ui.enabled", "false")
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.default.parallelism", "2")
        .getOrCreate()
    )

def build_pipeline(embeddings_model, ner_model):
    from pyspark.ml import Pipeline
    from sparknlp.annotator import NerConverter, NerDLModel, SentenceDetector, Tokenizer, WordEmbeddingsModel
    from sparknlp.base import DocumentAssembler

    document_assembler = DocumentAssembler().setInputCol("clean_content").setOutputCol("document")
    sentence_detector = SentenceDetector().setInputCols(["document"]).setOutputCol("sentence")
    tokenizer = Tokenizer().setInputCols(["sentence"]).setOutputCol("token")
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
    ner_converter = NerConverter().setInputCols(["sentence", "token", "ner"]).setOutputCol("ner_chunk")
    return Pipeline(
        stages=[document_assembler, sentence_detector, tokenizer, embeddings, ner_tagger, ner_converter]
    )


def chunk_confidence_expression():
    inside = "filter(ner, n -> n.begin >= c.begin AND n.end <= c.end AND n.metadata['confidence'] IS NOT NULL)"
    token_mean = (
        f"aggregate({inside}, "
        "named_struct('s', cast(0.0 as double), 'n', cast(0 as bigint)), "
        "(acc, n) -> named_struct('s', acc.s + cast(n.metadata['confidence'] as double), 'n', acc.n + 1), "
        "acc -> if(acc.n = 0, cast(null as double), acc.s / acc.n))"
    )
    return f"coalesce(cast(c.metadata['confidence'] as double), {token_mean})"


def annotations_to_structs(df, save_tokens):
    from pyspark.sql import functions as F

    sentences = F.transform(
        "sentence",
        lambda a: F.struct(
            a["metadata"]["sentence"].cast("int").alias("sentence_id"),
            a["begin"].cast("int").alias("begin"),
            a["end"].cast("int").alias("end"),
            a["result"].alias("text"),
        ),
    )
    mentions = F.expr(
        "transform(ner_chunk, c -> named_struct("
        "'text', c.result, "
        "'begin', cast(c.begin as int), "
        "'end', cast(c.end as int), "
        "'label', c.metadata['entity'], "
        "'sentence_id', cast(c.metadata['sentence'] as int), "
        f"'confidence', {chunk_confidence_expression()}))"
    )
    columns = ["document_id", sentences.alias("sentences"), mentions.alias("mentions")]
    if save_tokens:
        tokens = F.transform(
            "token",
            lambda t: F.struct(
                t["metadata"]["sentence"].cast("int").alias("sentence_id"),
                t["begin"].cast("int").alias("begin"),
                t["end"].cast("int").alias("end"),
                t["result"].alias("text"),
            ),
        )
        columns.append(tokens.alias("tokens"))
    return df.select(*columns)


def run(args):
    spark = start_spark(args.driver_memory)
    try:
        documents = spark.read.parquet(args.input)
        sample = documents.limit(1)

        if not sample.take(1):
            raise ValueError(
                f"Empty NLP input: {args.input}"
            )
        
        pipeline = build_pipeline(
            args.embeddings_model,
            args.ner_model
        )
        
        model = pipeline.fit(sample)
                structured = annotations_to_structs(model.transform(documents), args.save_tokens)
                structured.write.mode("overwrite").parquet(args.output)
    finally:
        try:
            spark.stop()
        except Exception:
            traceback.print_exc()


def main():
    args = parse_args()
    code = 0
    try:
        run(args)
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    raise SystemExit(code)


if __name__ == "__main__":
    main()
