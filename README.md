# Heart Disease Prediction Using Machine Learning

## About the Project

This project explores how machine learning can be used to identify possible signs of heart disease from patient health data. It uses a dataset containing different medical attributes and applies two classification techniques to study their prediction performance.

The main focus is to build both models, evaluate their results, and understand how their predictions differ.

The project was developed as part of the **Machine Learning (CS3002)** course.

## What This Project Does

- Reads and examines a heart disease dataset.
- Checks for missing entries and repeated records.
- Studies patterns in the data through graphical analysis.
- Builds two classification models.
- Compares model performance using different evaluation measures.
- Displays predictions for selected patient records.
- Saves graphs and evaluation results for further analysis.

## Tools and Libraries

The following tools were used during development:

| Tool | Application |
|---|---|
| Python | Writing the complete program |
| Pandas | Working with dataset records |
| NumPy | Numerical calculations |
| Scikit-learn | Building and testing ML models |
| Matplotlib | Creating graphs and charts |

## Project Files

```text
Heart-Disease-Prediction/
│
├── heart_disease_prediction.py
├── cleaned_merged_heart_dataset.csv
├── README.md
│
└── outputs/
    ├── fig1_eda.png
    ├── fig2_correlation.png
    ├── fig3_confusion_matrices.png
    ├── fig4_roc.png
    ├── fig5_feature_importance.png
    └── results_table.csv
```

The output files are created automatically after running the Python program.

## Understanding the Dataset

The input file used in this project is `cleaned_merged_heart_dataset.csv`. It contains patient information represented through numerical and categorical features.

Some of the attributes included are:

- Age and sex
- Type of chest pain
- Resting blood pressure
- Cholesterol level
- Fasting blood sugar
- Resting ECG results
- Maximum heart rate
- Exercise-induced angina
- ST depression
- Number of major blood vessels
- Thalassemia-related category

The column named `target` is used as the prediction variable.

| Target value | Meaning |
|---|---|
| 0 | No heart disease |
| 1 | Heart disease |

### Dataset Preparation

Before training the models, the program examines the dataset for missing values and duplicate entries.

Since the dataset combines records from multiple sources, repeated rows are removed to avoid having identical records appear in both training and testing data.

Dataset statistics reported by the program:

- Total records before duplicate removal: 1,888
- Duplicate records removed: 1,286
- Records remaining: 602
- Missing values: 0

## Models Implemented

Two machine learning approaches are used in this project.

### 1. Logistic Regression

Logistic Regression is used to classify records into one of two possible categories.

It estimates the probability of a patient belonging to the positive class. Since the input features have different scales, StandardScaler is included in the model pipeline before classification.

### 2. Random Forest

Random Forest works by combining the predictions of multiple decision trees.

Instead of depending on a single tree, it uses an ensemble of trees to make the final classification. It also provides feature importance scores, which help examine the contribution of different input attributes.

**Configuration used:**
- Number of trees: 100
- Maximum tree depth: 5
- Minimum samples per leaf: 3

## How the Program Works

The implementation follows this sequence:

1. **Reading the data:** The CSV file is loaded into a Pandas DataFrame.
2. **Checking the records:** The program displays the dataset size, missing values, and duplicate count.
3. **Removing repetitions:** Duplicate rows are dropped before model training.
4. **Exploring the data:** Graphs are created to examine the target distribution, age patterns, and feature correlations.
5. **Dividing the dataset:** The records are separated into training and testing portions in an 80:20 ratio.
6. **Creating models:** Logistic Regression and Random Forest classifiers are initialized.
7. **Testing consistency:** Five-fold stratified cross-validation is performed on the training portion.
8. **Checking predictions:** Both trained models are evaluated against the unseen test portion.
9. **Comparing performance:** Different evaluation scores and graphs are generated.
10. **Trying sample records:** Selected patient records from the test data are passed through both models to display their predicted probabilities.

## Model Evaluation

To compare the two classifiers, the program calculates the following measures:

| Metric | What it tells us |
|---|---|
| Accuracy | Overall correctness of predictions |
| Precision | Correctness of positive predictions |
| Recall | Ability to identify actual positive cases |
| F1-score | Balance between precision and recall |
| ROC-AUC | Ability to distinguish between the two classes |

A confusion matrix is also generated for each model. It helps examine correct predictions as well as the cases where the classifier makes mistakes.

## Graphs and Saved Results

Running the program creates five graphical outputs:

| File | Information displayed |
|---|---|
| `fig1_eda.png` | Class distribution and age comparison |
| `fig2_correlation.png` | Relationships between dataset attributes |
| `fig3_confusion_matrices.png` | Prediction results of both classifiers |
| `fig4_roc.png` | ROC curves for model comparison |
| `fig5_feature_importance.png` | Random Forest importance and Logistic Regression coefficients |

The file `results_table.csv` stores the evaluation scores of both models in tabular form.

All these files are saved inside the `outputs` directory.

## Running the Project

Follow these steps to execute the program on your computer.

**Step 1: Download or clone the repository**

```bash
git clone <your-repository-url>
```

**Step 2: Open the project directory**

```bash
cd Heart-Disease-Prediction
```

**Step 3: Install the dependencies**

```bash
pip install pandas numpy scikit-learn matplotlib
```

**Step 4: Execute the Python file**

```bash
python heart_disease_prediction.py
```

**Step 5: Check the generated files**

Once execution is complete, check the terminal for model evaluation details and open the `outputs` folder to view the generated graphs and CSV results.

**Important:** The dataset CSV file must be present in the same directory as the Python script.

## Possible Improvements

Some additions that could be explored in later versions include:

- Building a simple interface for entering patient details.
- Experimenting with additional classification algorithms.
- Applying hyperparameter tuning to compare different model configurations.
- Making predictions through a web application.
- Adding more detailed explanations of individual predictions.

## Project Disclaimer

This implementation is intended for learning and academic experimentation with machine learning. The predictions should not be treated as medical advice, a confirmed diagnosis, or a replacement for professional healthcare evaluation.


