
import numpy as np
from sklearn.tree import DecisionTreeClassifier

# --------------------------------------------------
# 1. CREATE SYNTHETIC TRAINING DATA
# --------------------------------------------------

def create_training_data():

    np.random.seed(42)

    records = []
    labels = []

    for i in range(500):

        accuracy = np.random.uniform(0, 100)
        hints = np.random.uniform(0, 5)
        response_time = np.random.uniform(10, 90)

        if accuracy >= 80 and hints <= 1.5 and response_time <= 45:
            level = "Advanced"

        elif accuracy < 50 or hints >= 3 or response_time >= 70:
            level = "Beginner"

        else:
            level = "Intermediate"

        records.append([
            accuracy,
            hints,
            response_time
        ])

        labels.append(level)

    return np.array(records), np.array(labels)

# --------------------------------------------------
# 2. TRAIN DECISION TREE MODEL
# --------------------------------------------------

X, y = create_training_data()

model = DecisionTreeClassifier(
    max_depth=4,
    random_state=42
)

model.fit(X, y)

# --------------------------------------------------
# 3. PREDICT LEARNING LEVEL
# --------------------------------------------------

def predict_learning_level(accuracy, hints, response_time):

    features = np.array([[
        accuracy,
        hints,
        response_time
    ]])

    prediction = model.predict(features)

    return prediction[0]

# --------------------------------------------------
# 4. PERSONALIZED RECOMMENDATIONS
# --------------------------------------------------

def get_recommendation(level):

    if level == "Advanced":

        return (
            "Excellent performance! Try advanced exercises, "
            "complex programming problems, and practical projects."
        )

    elif level == "Intermediate":

        return (
            "Good progress! Practice intermediate exercises "
            "and review concepts where mistakes occurred."
        )

    else:

        return (
            "Let's strengthen your fundamentals. Review basic "
            "concepts, use hints, and practice easier questions."
        )

# --------------------------------------------------
# 5. QUESTION BANK
# --------------------------------------------------

QUESTION_BANK = {

    "Beginner": [

        {
            "question": "Which function displays output in Python?",
            "options": ["input()", "print()", "type()", "len()"],
            "answer": "print()",
            "hint": "It displays messages on the screen."
        },

        {
            "question": "Which data type represents True or False?",
            "options": ["String", "Integer", "Boolean", "List"],
            "answer": "Boolean",
            "hint": "It has only two logical values."
        },

        {
            "question": "Which symbol represents a Python comment?",
            "options": ["//", "#", "**", "$"],
            "answer": "#",
            "hint": "It is also commonly used as a hashtag."
        }

    ],

    "Intermediate": [

        {
            "question": "Which keyword defines a function in Python?",
            "options": ["function", "def", "class", "method"],
            "answer": "def",
            "hint": "It is a three-letter keyword."
        },

        {
            "question": "What does len([1, 2, 3]) return?",
            "options": ["1", "2", "3", "6"],
            "answer": "3",
            "hint": "Count the elements."
        },

        {
            "question": "Which structure handles exceptions?",
            "options": [
                "if/else",
                "try/except",
                "for/while",
                "class/object"
            ],
            "answer": "try/except",
            "hint": "It handles errors during execution."
        }

    ],

    "Advanced": [

        {
            "question": "What does a Python generator produce?",
            "options": [
                "Values lazily through iteration",
                "Only strings",
                "Database tables",
                "Compiled executables"
            ],
            "answer": "Values lazily through iteration",
            "hint": "Generators commonly use the yield keyword."
        },

        {
            "question": "What is the purpose of a Python decorator?",
            "options": [
                "Modify or extend callable behavior",
                "Delete variables",
                "Create databases",
                "Install packages"
            ],
            "answer": "Modify or extend callable behavior",
            "hint": "It wraps another function."
        },

        {
            "question": "Why is a train-test split used?",
            "options": [
                "Evaluate performance on unseen data",
                "Delete features",
                "Increase dataset size",
                "Remove labels"
            ],
            "answer": "Evaluate performance on unseen data",
            "hint": "The test data is not used to train the model."
        }

    ]

}

# --------------------------------------------------
# 6. GET QUESTIONS BASED ON DIFFICULTY
# --------------------------------------------------

def get_questions(level):

    return QUESTION_BANK.get(
        level,
        QUESTION_BANK["Beginner"]
    )