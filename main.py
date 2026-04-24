import numpy as np
import matplotlib.pyplot as plt
import time

def load(filename):
    data = np.genfromtxt(filename)
    X = data[:, :9].astype(int)
    y = data[:, 9].astype(int)
    y = np.where(y == 2, 0, 1)
    return X, y

class NaiveBayes:
    def __init__(self, num_features=9, num_values=10):
        self.num_features = num_features
        self.num_values = num_values
        self.phi_y = None
        self.phi_x_y = None

    def fit(self, X, y):
        m = len(y)
        self.phi_y = (np.sum(y == 1) + 1) / (m + 2)
        self.phi_x_y = np.zeros((2, self.num_features, self.num_values))
        for c in [0, 1]:
            X_c = X[y == c]
            count_c = len(X_c)
            for j in range(self.num_features):
                for d in range(1, self.num_values + 1):
                    count_d = np.sum(X_c[:, j] == d)
                    self.phi_x_y[c, j, d - 1] = (count_d + 1) / (count_c + self.num_values)

    def predict(self, X):
        preds = []
        for x in X:
            probs = []
            for c in [0, 1]:
                prior = self.phi_y if c == 1 else 1 - self.phi_y
                log_p = np.log(prior)
                for j in range(self.num_features):
                    val = x[j]
                    log_p += np.log(self.phi_x_y[c, j, val - 1])
                probs.append(log_p)
            preds.append(np.argmax(probs))
        return np.array(preds)

    def predict_probability(self, X):
        probs = []
        for x in X:
            lps = []
            for c in [0, 1]:
                prior = self.phi_y if c == 1 else 1 - self.phi_y
                lp = np.log(prior)
                for j in range(self.num_features):
                    val = max(1, min(int(x[j]), 10))
                    lp += np.log(self.phi_x_y[c, j, val - 1])
                lps.append(lp)
            p1 = 1 / (1 + np.exp(lps[0] - lps[1]))
            probs.append(p1)
        return np.array(probs)

class LogisticRegression:
    def __init__(self, lr=0.01, iters=1000, r_lambda=0.01):
        self.lr = lr
        self.iters = iters
        self.r_lambda = r_lambda
        self.theta = None

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        m, n = X.shape
        self.theta = np.zeros(n + 1)
        X_bias = np.c_[np.ones(m), X]
        for _ in range(self.iters):
            h = self.sigmoid(X_bias @ self.theta)
            gradient = (X_bias.T @ (h - y)) / m
            reg_term = (self.r_lambda / m) * self.theta
            reg_term[0] = 0
            self.theta -= self.lr * (gradient + reg_term)

    def predict(self, X):
        X_bias = np.c_[np.ones(X.shape[0]), X]
        return (self.sigmoid(X_bias @ self.theta) >= 0.5).astype(int)

    def predict_probability(self, X):
        X_bias = np.c_[np.ones(X.shape[0]), X]
        return self.sigmoid(X_bias @ self.theta)
def get_matrix(y_true, y_pred):
    tp = np.sum((y_true == 1) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    return tp,tn,fp,fn,precision,recall
def calculate(y_true, y_pred):
    tp,tn,fp,fn,precision,recall=get_matrix(y_true,y_pred)
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn, "P": precision, "R": recall, "F1": f1}


def plot_roc_curve(y_true, prob_nb, prob_lr):
    def get_rates(probs):
        thresholds = np.linspace(0, 1, 100)
        tpr_list, fpr_list = [], []
        for t in thresholds:
            preds = (probs >= t).astype(int)
            tp, tn, fp, fn, _, _ = get_matrix(y_true, preds)
            tpr_list.append(tp / (tp + fn) if (tp + fn) > 0 else 0)
            fpr_list.append(fp / (fp + tn) if (fp + tn) > 0 else 0)
        return fpr_list, tpr_list

    fpr_nb, tpr_nb = get_rates(prob_nb)
    fpr_lr, tpr_lr = get_rates(prob_lr)

    plt.figure(figsize=(7, 7))
    plt.plot(fpr_nb, tpr_nb, label='Bayes', color='blue', linewidth=2)
    plt.plot(fpr_lr, tpr_lr, label='regresja Logistyczna', color='orange', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    plt.xlabel('precyzja')
    plt.ylabel('czułość')
    plt.title('krzywa ROC')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.show()

def run(X, y):
    fractions = [0.01, 0.02, 0.03, 0.125, 0.625, 1.0]
    res_nb = {f: [] for f in fractions}
    res_lr = {f: [] for f in fractions}

    for _ in range(5):
        idx0, idx1 = np.where(y == 0)[0], np.where(y == 1)[0]
        np.random.shuffle(idx0); np.random.shuffle(idx1)
        s0, s1 = int(len(idx0) * 2 / 3), int(len(idx1) * 2 / 3)
        train_idx = np.concatenate([idx0[:s0], idx1[:s1]])
        test_idx = np.concatenate([idx0[s0:], idx1[s1:]])
        X_tr, y_tr, X_te, y_te = X[train_idx], y[train_idx], X[test_idx], y[test_idx]

        for f in fractions:
            f0, f1 = np.where(y_tr == 0)[0], np.where(y_tr == 1)[0]
            curr = np.concatenate([f0[:max(1, int(f * len(f0)))], f1[:max(1, int(f * len(f1)))]])
            X_f, y_f = X_tr[curr], y_tr[curr]

            nb = NaiveBayes(); nb.fit(X_f, y_f)
            res_nb[f].append(np.mean(nb.predict(X_te) != y_te))

            lr = LogisticRegression(lr=0.1, iters=500); lr.fit(X_f, y_f)
            res_lr[f].append(np.mean(lr.predict(X_te) != y_te))

    plt.figure(figsize=(10, 5))
    for res, label, col in [(res_nb, 'NB', 'blue'), (res_lr, 'LR', 'orange')]:
        means = [np.mean(res[f]) for f in fractions]
        stds = [np.std(res[f]) for f in fractions]
        plt.plot(fractions, means, label=label, marker='o', color=col)
        plt.fill_between(fractions, np.array(means) - stds, np.array(means) + stds, alpha=0.2, color=col)
    plt.xlabel('frakcja danych'); plt.ylabel('Błąd'); plt.legend(); plt.show()

    print("NB:", calculate(y_te, nb.predict(X_te)))
    print("LR:", calculate(y_te, lr.predict(X_te)))

    prob_nb = nb.predict_probability(X_te)
    prob_lr = lr.predict_probability(X_te)
    plot_roc_curve(y_te, prob_nb, prob_lr)

X, y = load('rp.data')
run(X, y)