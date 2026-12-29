# Model Card
For additional information see the Model Card paper: https://arxiv.org/pdf/1810.03993.pdf

## Model Details
I went with Random Forest Classifier since it can work with the data without having to scale the numerical features. I used scikit-learn 1.5.1 with the default hyperparameters and random_state=42.

## Intended Use
The model was built to predict whether someone makes over $50K a year. From a business perspective, understanding the income distribution could be useful for market research. I would keep this model for educational use rather than making decisions on individuals.

## Training Data
Out of the 32,561 records from the Census Income dataset, 26,048 were used to train the model. Since the income groups are uneven, I used stratification for the 80/20 split. The categorical columns were processed with OneHotEncoder and salary with LabelBinarizer.
Data source: https://archive.ics.uci.edu/ml/datasets/census+income

## Evaluation Data
The other 6,513 records were used to see how well the model performs on data it has not trained on. I reused the encoder and label binarizer from training and looked at the performance of 101 slices.

## Metrics
Precision: 0.7353
Recall: 0.6378
F1: 0.6831
My main concern with the results is recall since we are missing around 36% of the people making over $50K. Depending on the business objective, missing that many people could be an issue. Individual slice results are in slice_output.txt.

## Ethical Considerations
The F1 scores between male and female are fairly close. What stood out more to me was the White group with an F1 of 0.6861 compared to Amer-Indian-Eskimo at 0.5333. There are 5,533 records compared to only 73, so I would want to look further into the data representation and potential bias.

## Caveats and Recommendations
There are 24 duplicate rows and missing information marked with question marks that I kept in the dataset. Around 76% of the data also falls under $50K or less. Some slices have perfect scores with very little data, which can be misleading due to sample size and the zero_division setting. I would work on the data quality and do further testing before considering this model for business use.