# E-commerce LLM Application

An AI-powered e-commerce application built with large language models, covering three tasks on cell phone data: advertisement generation, product recommendation, and customer review analysis. This was developed for the COMP6012 (LLM and Applications) course at the University of Adelaide.

## What the project does

**Task 1: Advertisement generation**
- Uses BLIP2 (`Salesforce/blip2-opt-2.7b`) to caption images from the `daekeun-ml/mobile-icons-poc` dataset and match them to text prompts using sentence embeddings (`all-MiniLM-L6-v2`).
- Generates sales slogans for three audiences (young tech-savvy users, business professionals, budget-conscious customers) and overlays them on the product image with PIL.
- Advanced feature: compares BLIP2 with LLaVA-1.5-7B (4-bit) for emotional and humorous slogan styles.

**Task 2: Product recommendation**
- Cleans the Amazon cell phones dataset and extracts features (brand, storage, RAM, camera, battery) from product titles using regex.
- Two-stage pipeline: a pandas pre-filter over all items, then TableLLM-7B explains the matches.
- Gradio web interface where users type what they want in plain English.
- Advanced feature: Mistral-7B-Instruct-v0.2 for richer recommendation text.

**Task 3: Customer review analysis**
- Qwen3-4B (4-bit) classifies sentiment (positive / neutral / negative) for about 68k reviews, and accuracy is checked against labels derived from star ratings.
- Summarises the top 3 positive and negative themes and generates product improvement suggestions.

## Results

Task 1 matched images:

![Task 1 matched images](images/task1_matched_images.png)

Task 1 generated advertisements:

![Task 1 advertisements](images/task1_advertisements.png)

Task 3 sentiment distribution:

![Task 3 sentiment](images/task3_sentiment_analysis.png)

## Tech stack

Python, PyTorch, Hugging Face Transformers, bitsandbytes (4-bit quantisation), sentence-transformers, Gradio, pandas, scikit-learn, matplotlib, Pillow.

## Project structure

```
ecommerce-llm-app/
├── notebooks/
│   └── ecommerce_llm_app.ipynb   # full project code
├── images/                       # figures from the notebook
├── outputs/                      # generated CSV/text results (optional)
├── requirements.txt
├── .gitignore
└── README.md
```

## How to run

The models are large, so a GPU is needed. The easiest way is Google Colab.

1. Open `notebooks/ecommerce_llm_app.ipynb` in Google Colab.
2. Set the runtime to GPU (Runtime > Change runtime type > T4 GPU or better).
3. Run the cells from top to bottom. The first cell installs the packages.
4. Datasets are downloaded automatically from Hugging Face and Kaggle (via `kagglehub`). If the Kaggle download fails, download the [Amazon cell phones reviews dataset](https://www.kaggle.com/datasets/grikomsn/amazon-cell-phones-reviews) manually and upload `20191226-items.csv` and `20191226-reviews.csv`.

To run locally instead:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/ecommerce_llm_app.ipynb
```

Note: running Qwen3-4B on all reviews takes a long time on a free T4 GPU. The notebook has a `RUN_FULL_QWEN3` switch to run on a 2,000-review sample instead.

## Limitations

- BLIP2 is mainly a captioning model, so its slogans are weak and sometimes repeat the prompt. LLaVA gives better results.
- Sentiment accuracy is measured against star-rating labels, which are only a proxy for true sentiment (a 3-star review can still be positive).
- The recommendation filter uses simple keyword rules, so unusual query wording may not be understood.
- Dataset and model files are not included in this repo because of their size. They are downloaded when the notebook runs.

## Author

Sourabh Rode, Master of Data Science, University of Adelaide
