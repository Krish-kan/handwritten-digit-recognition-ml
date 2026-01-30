from sklearn.metrics import accuracy_score

def evaluate_models(models, x_test, y_test):
    for name, model in models.items():
        predictions = model.predict(x_test)
        accuracy = accuracy_score(y_test, predictions)
        print(f"{name} Accuracy: {accuracy:.4f}")
