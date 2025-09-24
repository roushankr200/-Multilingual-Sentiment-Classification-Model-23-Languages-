import json
import sys
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline


def main() -> None:
    project_dir = Path(__file__).parent.resolve()

    texts: list[str]
    if len(sys.argv) > 1:
        texts = sys.argv[1:]
    else:
        texts = [
            "I love this product!",
            "Ce service est terrible.",
            "产品质量不错，但物流有点慢。",
        ]

    tokenizer = AutoTokenizer.from_pretrained(str(project_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(project_dir))
    clf = pipeline("sentiment-analysis", model=model, tokenizer=tokenizer, device=-1)

    results = clf(texts)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()