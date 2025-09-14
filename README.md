# Medical Fine-Tuning with QLoRA using Unsloth

This project fine-tunes a medical language model using **QLoRA (Quantized Low-Rank Adaptation)** with **Unsloth** in Google Colab.

## Steps
1. Open `notebooks/qlora_finetuning.ipynb` in Google Colab.
2. Install dependencies from `requirements.txt`.
3. Upload your dataset to `dataset/medical_data.json`.
4. Run the notebook to fine-tune the model.
5. Evaluate the model using `src/evaluate.py`.

## Example Query
**Q:** What are common symptoms of diabetes?  
**A:** Increased thirst, frequent urination, fatigue, and blurred vision.
