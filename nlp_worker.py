
    
  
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

