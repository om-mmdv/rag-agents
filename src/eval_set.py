"""
Evaluation questions: each has the document that contains the answer and a
keyword the retrieved text should contain.

CHECK every item against the files in docs/ before trusting the metrics.
"""

EVAL_SET = [
    {"q": "What top-1 accuracy did the best CIFAR-100 model reach?",
     "source": "cifar100-classifier", "keyword": "75.63"},
    {"q": "Which model won on the California housing data?",
     "source": "california-housing", "keyword": "Gradient Boosting"},
    {"q": "What was the p-value of the marketing A/B test?",
     "source": "ab-testing-marketing", "keyword": "1.7e-13"},
    {"q": "Why was accuracy not used for fraud detection?",
     "source": "fraud-detection", "keyword": "99.83"},
    {"q": "How was the review sentiment label created from stars?",
     "source": "amazon-sentiment", "keyword": "3-star"},
    {"q": "What was the best model for forecasting store sales?",
     "source": "favorita-forecast", "keyword": "Boosting"},
    {"q": "How many duplicated review texts were found in Amazon data?",
     "source": "amazon-sentiment", "keyword": "30.8"},
    {"q": "Which features were most important for house prices?",
     "source": "california-housing", "keyword": "Latitude"},
    {"q": "Which unsupervised method was compared with supervised fraud detection?",
     "source": "fraud-detection", "keyword": "Isolation Forest"},
    {"q": "How many extra purchases did the ad produce?",
     "source": "ab-testing-marketing", "keyword": "4,300"},
]