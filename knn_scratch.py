import numpy as np

class KNNFromScratch:

    def __init__(self, k=5):
        self.k = k

    def fit(self, X_train, y_train):
        self.X_train = np.array(X_train)
        self.y_train = np.array(y_train)

    def predict(self, X_test):

        X_test = np.array(X_test)

        predictions = []

        for test_point in X_test:

            distances = np.sqrt(
                np.sum(
                    (self.X_train - test_point) ** 2,
                    axis=1
                )
            )

            nearest_indices = np.argsort(distances)[:self.k]

            nearest_labels = self.y_train[nearest_indices]

            prediction = np.bincount(nearest_labels).argmax()

            predictions.append(prediction)

        return np.array(predictions)