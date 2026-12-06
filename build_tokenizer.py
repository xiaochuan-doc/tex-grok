
from datasets import load_dataset
from tqdm import tqdm

from config import Config
from latex_tokenizer import LatexTokenizer


def main():

    cfg = Config()

    print("=" * 60)
    print("Building LaTeX BPE Tokenizer")
    print("=" * 60)

    ds = load_dataset(
        cfg.dataset_name,
        split="train",
    )

    if cfg.max_samples is not None:

        ds = ds.select(
            range(
                min(
                    cfg.max_samples,
                    len(ds),
                )
            )
        )

    print(f"Dataset size: {len(ds)}")

    def formula_generator():

        for item in tqdm(
            ds,
            total=len(ds),
            desc="Reading formulas",
        ):

            formula = item["latex_formula"]

            if isinstance(formula, str):
                yield formula

    tokenizer = LatexTokenizer()

    tokenizer.train(
        texts=formula_generator(),
        vocab_size=cfg.tokenizer_vocab_size,
        min_frequency=cfg.tokenizer_min_frequency,
    )

    tokenizer.save(cfg.tokenizer_path)

    print("=" * 60)
    print("Tokenizer completed")
    print(f"Vocabulary size: {len(tokenizer)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
