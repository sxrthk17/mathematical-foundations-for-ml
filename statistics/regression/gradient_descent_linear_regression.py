class MultipleLinearRegression:
    def __init__(self):
        self.beta_hat = None
        self.intercept_ = None
        self.coef_ = None
        self.loss_history_ = None
        self.lr_ = None
        self.lr_limit_ = None
        self.n_iter_ = None


    def _add_intercept(self, X):
        X = np.asarray(X, dtype=float)

        return np.c_[np.ones(X.shape[0]), X]

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        X_design = self._add_intercept(X)

        XTX = X_design.T @ X_design

        XTy = X_design.T @ y

        cond_number = np.linalg.cond(XTX)
        print(f"Condition Number: {cond_number}")

        self.beta_hat = np.linalg.solve(XTX, XTy)
        self.intercept_ = self.beta_hat[0]
        self.coef_ = self.beta_hat[1:]

        return self

    def fit_gd(self, X, y, lr_=None, epochs=1000, tolerance=1e-3):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        X = self._add_intercept(X)
        XTX = X.T @ X
        n = X.shape[0]

        H = (2/n) * XTX
        eigen_values = np.linalg.eigvalsh(H)


        max_ev = np.max(eigen_values)
        cond_number = max_ev / np.min(eigen_values)
        print(f"Condition Number: {cond_number}")
        min_ev = np.min(eigen_values)
        print("Min Eigen Value: ", min_ev)

        self.lr_limit_ = 2 / max_ev
        self.lr_ = lr_ if lr_ is not None else 1 / max_ev
        print(f"Learning Rate: {self.lr_} Limit: {self.lr_limit_}, Max Eigen value: {max_ev}")

        if self.lr_ >= self.lr_limit_:
            print("Warning: lr_ is at or above the stability limit, expect divergence")

        self.beta_hat = np.zeros(X.shape[1]) # jitne columns h, utne B aur ek intercept ke liye pehla wala !!
        
        self.loss_history_ = []
        self.n_iter_ = epochs
        for epoch in range(epochs):
            y_pred = X @ self.beta_hat
            gradient = -(2/n) * X.T @(y - y_pred)
            self.beta_hat = self.beta_hat - self.lr_ * gradient
            loss = np.mean((y - y_pred) ** 2)
            self.loss_history_.append(loss)
            self.n_iter_ = epoch + 1


            if not np.isfinite(loss):
                print("Diverged at epoch:", epoch)
                break

            if epoch > 0 and abs(self.loss_history_[-2] - self.loss_history_[-1]) < tolerance:
                print("Converged at epoch: ", epoch)
                break

        self.intercept_ = self.beta_hat[0] ## B0
        self.coef_ = self.beta_hat[1:] ## B1 to Bn
        return self

    def predict(self, X):
        if self.beta_hat is None:
            raise ValueError("Model is not fitted yet! Please Call .fit() first")
        X = np.asarray(X, dtype=float)
        X_test_design = self._add_intercept(X)
        return X_test_design @ self.beta_hat

    def residual(self, X, y):
        y = np.asarray(y, dtype=float)
        y_pred = self.predict(X)

        residual = y - y_pred
        return residual

    def r2_score(self, X, y):
        y = np.asarray(y, dtype=float)

        y_pred = self.predict(X)

        ss_residual = np.sum((y - y_pred) ** 2)
        ss_total = np.sum((y- np.mean(y)) ** 2)

        if ss_total == 0.0:
            return 0

        return 1 - (ss_residual/ss_total)


