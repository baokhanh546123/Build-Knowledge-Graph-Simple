import argparse
import os
import sys
import traceback

SPARKNLP_PACKAGE = "com.johnsnowlabs.nlp:spark-nlp-spark400_2.13:7.0.2"


def parse_args():
    parser = argparse.ArgumentParser(
        description="ESKG NLP worker: NER + POS + Dependency Parsing (one batch, one process)"
    )
    parser.add_argument("--input", required=True, help="Đường dẫn file/thư mục Parquet đầu vào")
    parser.add_argument("--output", required=True, help="Đường dẫn thư mục Parquet đầu ra")
    parser.add_argument("--driver-memory", default="5g", help="Bộ nhớ cấp cho Spark driver (mặc định: 5g)")
    parser.add_argument("--cores", default="2", help="Số luồng CPU cho mỗi worker (mặc định: 2)")
    parser.add_argument("--embeddings-model", default="glove_100d", help="Pretrained WordEmbeddingsModel")
    parser.add_argument("--ner-model", default="onto_100", help="Pretrained NerDLModel (khuyên dùng onto_100)")
    parser.add_argument("--pos-model", default="pos_anc", help="Pretrained PerceptronModel cho POS tagging")
    parser.add_argument(
        "--dep-model", default="dependency_conllu", help="Pretrained DependencyParserModel"
    )
    parser.add_argument(
        "--pipeline-path",
        default=None,
        help="Đường dẫn PipelineModel đã lưu sẵn trên đĩa (bỏ qua bước tải pretrained nếu có)",
    )
    parser.add_argument(
        "--ivy-dir",
        default="/tmp/.ivy2_eskg",
        help="Thư mục cache Ivy riêng để tránh xung đột lock khi chạy nhiều worker",
    )
    return parser.parse_args()


def start_spark(driver_memory, cores, ivy_dir):
    os.environ.pop("PYSPARK_SUBMIT_ARGS", None)
    from pyspark.sql import SparkSession

    master = "local[*]" if str(cores) == "*" else f"local[{cores}]"

    return (
        SparkSession.builder
        .appName("eskg-nlp-worker")
        .master(master)
        .config("spark.driver.memory", driver_memory)
        .config("spark.driver.maxResultSize", "512m")
        .config("spark.ui.enabled", "false")
        .config("spark.jars.packages", SPARKNLP_PACKAGE)
        .config("spark.jars.ivy", ivy_dir)
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.kryoserializer.buffer.max", "1000M")
        .config("spark.sql.shuffle.partitions", str(cores) if str(cores).isdigit() else "2")
        .config("spark.default.parallelism", str(cores) if str(cores).isdigit() else "2")
        .getOrCreate()
    )


def build_pipeline(embeddings_model, ner_model, pos_model, dep_model):
    from pyspark.ml import Pipeline
    from sparknlp.annotator import (
        DependencyParserModel,
        NerConverter,
        NerDLModel,
        PerceptronModel,
        SentenceDetector,
        Tokenizer,
        WordEmbeddingsModel,
    )
    from sparknlp.base import DocumentAssembler

    document_assembler = DocumentAssembler().setInputCol("clean_content").setOutputCol("document")
    sentence_detector = SentenceDetector().setInputCols(["document"]).setOutputCol("sentence")
    tokenizer = Tokenizer().setInputCols(["sentence"]).setOutputCol("token")

    pos_tagger = (
        PerceptronModel.pretrained(pos_model, "en")
        .setInputCols(["sentence", "token"])
        .setOutputCol("pos")
    )
    dep_parser = (
        DependencyParserModel.pretrained(dep_model, "en")
        .setInputCols(["sentence", "pos", "token"])
        .setOutputCol("dependency")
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
    ner_converter = NerConverter().setInputCols(["sentence", "token", "ner"]).setOutputCol("ner_chunk")

    return Pipeline(
        stages=[
            document_assembler,
            sentence_detector,
            tokenizer,
            pos_tagger,
            dep_parser,
            embeddings,
            ner_tagger,
            ner_converter,
        ]
    )


def load_or_build_model(documents, args):
    from pyspark.ml import PipelineModel

    if args.pipeline_path and os.path.exists(args.pipeline_path):
        return PipelineModel.load(args.pipeline_path)

    pipeline = build_pipeline(
        embeddings_model=args.embeddings_model,
        ner_model=args.ner_model,
        pos_model=args.pos_model,
        dep_model=args.dep_model,
    )
    return pipeline.fit(documents.limit(0))


def chunk_confidence_expression():
    inside = "filter(ner, n -> n.begin >= c.begin AND n.end <= c.end AND n.metadata['confidence'] IS NOT NULL)"
    token_mean = (
        f"aggregate({inside}, "
        "named_struct('s', cast(0.0 as double), 'n', cast(0 as bigint)), "
        "(acc, n) -> named_struct('s', acc.s + cast(n.metadata['confidence'] as double), 'n', acc.n + 1), "
        "acc -> if(acc.n = 0, cast(null as double), acc.s / acc.n))"
    )
    return f"coalesce(cast(c.metadata['confidence'] as double), {token_mean})"


def annotations_to_structs(df):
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

    tokens_with_dep = F.expr(
        """
        transform(
            arrays_zip(token, pos, dependency),
            (z, idx) -> named_struct(
                'global_idx', idx,
                'sentence_id', cast(z.token.metadata['sentence'] as int),
                'begin', cast(z.token.begin as int),
                'end', cast(z.token.end as int),
                'text', z.token.result,
                'pos', z.pos.result,
                'head', cast(z.dependency.metadata['head'] as int)
            )
        )
        """
    )

    df_structured = df.withColumn("sentences", sentences).withColumn("_raw_tokens", tokens_with_dep)

    tokens_indexed = F.expr(
        """
        transform(
            _raw_tokens,
            t -> named_struct(
                'token_idx', size(filter(_raw_tokens, x -> x.sentence_id == t.sentence_id AND x.global_idx <= t.global_idx)),
                'sentence_id', t.sentence_id,
                'begin', t.begin,
                'end', t.end,
                'text', t.text,
                'pos', t.pos,
                'head', t.head
            )
        )
        """
    )

    df_structured = df_structured.withColumn("tokens", tokens_indexed)

    mentions = F.expr(
        f"""
        transform(
            ner_chunk,
            c -> named_struct(
                'text', c.result,
                'begin', cast(c.begin as int),
                'end', cast(c.end as int),
                'label', c.metadata['entity'],
                'sentence_id', cast(c.metadata['sentence'] as int),
                'confidence', {chunk_confidence_expression()},
                'token_indices', transform(
                    filter(
                        tokens,
                        t -> t.sentence_id == cast(c.metadata['sentence'] as int)
                             AND t.begin >= cast(c.begin as int)
                             AND t.end <= cast(c.end as int)
                    ),
                    t -> t.token_idx
                )
            )
        )
        """
    )

    return df_structured.select(
        "document_id",
        "sentences",
        mentions.alias("mentions"),
        "tokens",
    )


def run(args):
    spark = start_spark(args.driver_memory, args.cores, args.ivy_dir)
    try:
        documents = spark.read.parquet(args.input)
        model = load_or_build_model(documents, args)
        structured = annotations_to_structs(model.transform(documents))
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
