# AI models for diabetic retinopathy and glaucoma

The tool runs two separate models on one uploaded fundus (retina) photo. Diabetic retinopathy (DR) uses RETFound, a retina foundation model, plus a logistic regression classifier. Glaucoma uses a fine-tuned ResNet18 convolutional network.

| | Diabetic retinopathy | Glaucoma |
| --- | --- | --- |
| Backbone | RETFound (ViT-Large, retina-pretrained) | ResNet18 (ImageNet-pretrained) |
| Method | Frozen feature extraction + classifier | End-to-end fine-tuning (transfer learning) |
| Classifier | Multinomial logistic regression | ResNet18's own 2-class head |
| Output | 5 stages (0–4) | Normal vs glaucoma suspect |
| Training data | APTOS 2019 (3,662 images) | G1020 + ORIGA + REFUGE (~800 images) |
| Code | `scripts/train_dr_classifier.py` | `scripts/train_glaucoma_e2e.py` |

Both models take a 224 × 224 image with ImageNet normalization. In production, both run on the remote Hugging Face Space (`remote_extractor_space`), because RETFound is too large for the 512 MB Render server.

## Diabetic retinopathy

DR is graded into 5 stages by a logistic regression classifier trained on RETFound image features. RETFound is not retrained; it only turns each image into numbers.

**Model:** RETFound, a Vision Transformer Large (ViT-L) pretrained on about 1.6 million retinal images. Checkpoint: `retfound_cfp_vit_large_clean.pth`.

**Method (feature extraction + linear classifier):**

1. Resize the image to 224 × 224 and normalize it.
2. Pass it through the frozen RETFound backbone and keep the CLS token: a 1,024-number feature vector.
3. Standardize the features with a StandardScaler (`models/scaler.pkl`).
4. Classify with multinomial logistic regression (`models/aptos_classifier.pkl`): lbfgs solver, up to 5,000 iterations.
5. Return the stage with the highest probability, plus all 5 probabilities. Predictions under 60% confidence are flagged for manual review.

**Training:** APTOS 2019 Blindness Detection, 3,662 images, split 80/20 (2,929 train, 733 validation, seed 42). The classes are imbalanced, so balanced class weights were used.

| Stage | Label | Training images |
| --- | --- | --- |
| 0 | No DR | 1,805 |
| 1 | Mild NPDR | 370 |
| 2 | Moderate NPDR | 999 |
| 3 | Severe NPDR | 193 |
| 4 | Proliferative DR | 295 |

## Glaucoma

Glaucoma is a yes/no call from a fine-tuned ResNet18, which reached a validation ROC-AUC of 0.746. RETFound is not used here: its features did not separate glaucoma from normal eyes.

**Model:** ResNet18, an 18-layer convolutional neural network pretrained on ImageNet. Checkpoint: `models/glaucoma_resnet18.pth`.

**Method (transfer learning, end-to-end fine-tuning):**

1. Freeze ResNet18's early layers. Retrain only the last block (layer4) and a new head: dropout 0.5, then a 2-class linear layer.
2. Augment training images: random crop, horizontal and vertical flips, rotation up to 20°, brightness/contrast changes.
3. Balance the classes with a weighted sampler and a class-weighted cross-entropy loss.
4. Train with Adam (learning rate 5e-5, weight decay 1e-4) and a cosine schedule, for up to 25 epochs; stop early after 5 epochs with no improvement in validation AUC.
5. Set the decision threshold with Youden's J (balances sensitivity and specificity). Saved threshold: 0.788 — a glaucoma probability at or above it means "Glaucoma Suspect".

**Training:** about 800 images pooled from G1020, ORIGA and REFUGE, with an 80/20 stratified split (seed 42).

An earlier approach — frozen ResNet18 features (512 numbers) fed to SVM, random forest, gradient boosting and logistic regression — is still in `scripts/train_glaucoma_classifier.py`. The app only uses it if the fine-tuned model is missing.

## Limitations

Both models are screening aids, not diagnostic devices; every positive result should go to an ophthalmologist.

- **DR classifier needs retraining.** A loader bug once made RETFound load random weights. The bug is fixed, but `aptos_classifier.pkl` was trained on those features and should be retrained on APTOS.
- **No DR accuracy figure is recorded.** `training_metadata.json` logs the data and settings but no validation score.
- **Glaucoma accuracy is moderate.** An AUC of 0.746 is fair for screening; more labeled glaucoma images (1,000+) would help most.
- **Single image, single eye.** Neither model uses patient history, eye pressure or OCT scans.
