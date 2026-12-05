import os
import csv
import numpy as np
import matplotlib.pyplot as plt


# -------------------- Data --------------------

# Living area, bedrooms, and price (in $1000s)
x = np.array([
    [2104, 3],
    [1600, 3],
    [2400, 3],
    [1416, 2],
    [3000, 4]
], dtype=float)

y = np.array([400, 330, 369, 232, 540], dtype=float)

m = len(y)

OUTPUT_FOLDER = "outputs"
FIGURE_FOLDER = os.path.join(OUTPUT_FOLDER, "figures")

os.makedirs(FIGURE_FOLDER, exist_ok=True)


# -------------------- Helper functions --------------------

def make_design_matrix(features):
    # Add a column of ones for theta_0
    ones = np.ones((len(features), 1))
    X = np.column_stack((ones, features))
    return X


def calculate_cost(X, y, theta):
    predictions = X @ theta
    errors = predictions - y
    J = np.sum(errors ** 2) / 2
    return J


def normal_equation(X, y):
    # Solve (X.T X) theta = X.T y
    theta = np.linalg.solve(X.T @ X, X.T @ y)
    return theta


def batch_gradient_descent(X, y, alpha, theta_star, max_iterations=10000):
    theta = np.zeros(X.shape[1])
    cost_history = []
    stop_reason = "maximum iterations"

    J_star = calculate_cost(X, y, theta_star)

    for iteration in range(1, max_iterations + 1):
        predictions = X @ theta
        errors = predictions - y

        gradient = X.T @ errors
        theta = theta - alpha * gradient

        J = calculate_cost(X, y, theta)
        cost_history.append(J)

        if not np.isfinite(J) or J > 1e12:
            stop_reason = "diverged"
            break

        if J - J_star < 0.01:
            stop_reason = "target reached"
            break

    return theta, cost_history, stop_reason


def incremental_gradient_descent(X, y, alpha, theta_star, seed,
                                 max_epochs=10000):
    theta = np.zeros(X.shape[1])
    rng = np.random.default_rng(seed)

    J_star = calculate_cost(X, y, theta_star)
    cost_history = []
    stop_reason = "maximum epochs"

    for epoch in range(1, max_epochs + 1):
        # Visit all training examples in a new random order
        order = rng.permutation(len(y))

        for i in order:
            prediction = X[i] @ theta
            error = prediction - y[i]

            # Update theta using only one training example
            theta = theta - alpha * error * X[i]

            J = calculate_cost(X, y, theta)

            if not np.isfinite(J) or J > 1e12:
                stop_reason = "diverged"
                cost_history.append(J)
                return theta, epoch, J, stop_reason, cost_history

        # Check the stopping condition after each complete epoch
        J = calculate_cost(X, y, theta)
        cost_history.append(J)

        if not np.isfinite(J) or J > 1e12:
            stop_reason = "diverged"
            break

        if J - J_star < 0.01:
            stop_reason = "target reached"
            break

    return theta, epoch, J, stop_reason, cost_history


def convert_theta_to_original_units(theta_scaled, means, stds):
    # Convert coefficients from standardized features to original features
    theta_original = np.zeros(3)

    theta_original[1] = theta_scaled[1] / stds[0]
    theta_original[2] = theta_scaled[2] / stds[1]

    theta_original[0] = (
        theta_scaled[0]
        - theta_scaled[1] * means[0] / stds[0]
        - theta_scaled[2] * means[1] / stds[1]
    )

    return theta_original


def save_rows(filename, header, rows):
    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


# -------------------- Build matrices --------------------

X_raw = make_design_matrix(x)

means = np.mean(x, axis=0)
stds = np.std(x, axis=0)

# Standardize the two features. The column of ones is not scaled.
x_scaled = (x - means) / stds
X_scaled = make_design_matrix(x_scaled)


# -------------------- Normal equation --------------------

theta_normal = normal_equation(X_raw, y)
J_star = calculate_cost(X_raw, y, theta_normal)

# The solution in scaled units is also calculated for the scaled runs
theta_normal_scaled = normal_equation(X_scaled, y)
J_star_scaled = calculate_cost(X_scaled, y, theta_normal_scaled)


# -------------------- Batch gradient descent: raw features --------------------

theta_raw, raw_costs, raw_stop = batch_gradient_descent(
    X_raw, y, 0.000001, theta_normal
)

raw_final_cost = raw_costs[-1]


# -------------------- Batch gradient descent: scaled features --------------------

batch_alphas = [0.01, 0.05, 0.1]
batch_results = []
batch_plot_data = []

for alpha in batch_alphas:
    theta_scaled, costs, reason = batch_gradient_descent(
        X_scaled, y, alpha, theta_normal_scaled
    )

    theta_original = convert_theta_to_original_units(
        theta_scaled, means, stds
    )

    batch_results.append([
        alpha,
        len(costs),
        reason,
        costs[-1],
        theta_original[0],
        theta_original[1],
        theta_original[2]
    ])

    batch_plot_data.append((alpha, costs))


# -------------------- Incremental gradient descent experiment --------------------

incremental_alphas = [0.01, 0.05]
seeds = list(range(20))

all_incremental_rows = []
incremental_summary_rows = []

for alpha in incremental_alphas:
    successful_epochs = []
    target_count = 0
    max_count = 0
    diverged_count = 0

    for seed in seeds:
        theta, epochs, final_J, reason, costs = incremental_gradient_descent(
            X_scaled, y, alpha, theta_normal_scaled, seed
        )

        theta_original = convert_theta_to_original_units(
            theta, means, stds
        )

        all_incremental_rows.append([
            alpha,
            seed,
            epochs,
            reason,
            final_J,
            theta_original[0],
            theta_original[1],
            theta_original[2]
        ])

        if reason == "target reached":
            target_count += 1
            successful_epochs.append(epochs)
        elif reason == "maximum epochs":
            max_count += 1
        else:
            diverged_count += 1

    # Statistics are calculated only for runs that reached the target
    if len(successful_epochs) > 0:
        mean_epochs = np.mean(successful_epochs)
        std_epochs = np.std(successful_epochs, ddof=1) if len(successful_epochs) > 1 else 0
        min_epochs = np.min(successful_epochs)
        max_epochs = np.max(successful_epochs)
        median_epochs = np.median(successful_epochs)
        q1 = np.percentile(successful_epochs, 25)
        q3 = np.percentile(successful_epochs, 75)
        iqr_epochs = q3 - q1
    else:
        mean_epochs = ""
        std_epochs = ""
        min_epochs = ""
        max_epochs = ""
        median_epochs = ""
        iqr_epochs = ""

    incremental_summary_rows.append([
        alpha,
        target_count,
        max_count,
        diverged_count,
        mean_epochs,
        std_epochs,
        min_epochs,
        max_epochs,
        median_epochs,
        iqr_epochs
    ])


# -------------------- Prediction --------------------

new_house = np.array([1, 2000, 3], dtype=float)
predicted_price = new_house @ theta_normal


# -------------------- Save results --------------------

save_rows(
    os.path.join(OUTPUT_FOLDER, "batch_results.csv"),
    ["alpha", "iterations", "stop_reason", "final_J",
     "theta_0_original", "theta_1_original", "theta_2_original"],
    batch_results
)

save_rows(
    os.path.join(OUTPUT_FOLDER, "incremental_results.csv"),
    ["alpha", "seed", "epochs", "stop_reason", "final_J",
     "theta_0_original", "theta_1_original", "theta_2_original"],
    all_incremental_rows
)

save_rows(
    os.path.join(OUTPUT_FOLDER, "incremental_summary.csv"),
    ["alpha", "target_reached_runs", "maximum_epoch_runs", "diverged_runs",
     "mean_epochs", "standard_deviation", "minimum", "maximum",
     "median", "interquartile_range"],
    incremental_summary_rows
)

with open(os.path.join(OUTPUT_FOLDER, "results.txt"), "w", encoding="utf-8") as file:
    file.write("LINEAR REGRESSION RESULTS\n")
    file.write("=========================\n\n")

    file.write("Normal Equation\n")
    file.write(f"theta = {theta_normal}\n")
    file.write(f"J* = {J_star:.6f}\n\n")

    file.write("Batch Gradient Descent on raw features\n")
    file.write("alpha = 0.000001\n")
    file.write(f"iterations = {len(raw_costs)}\n")
    file.write(f"stop reason = {raw_stop}\n")
    file.write(f"final J = {raw_final_cost:.6f}\n\n")

    file.write("Batch Gradient Descent on scaled features\n")
    for result in batch_results:
        file.write(
            f"alpha={result[0]}, iterations={result[1]}, "
            f"stop={result[2]}, final J={result[3]:.6f}\n"
        )
        file.write(
            f"theta in original units = "
            f"[{result[4]:.6f}, {result[5]:.6f}, {result[6]:.6f}]\n"
        )

    file.write("\nIncremental Gradient Descent summary\n")
    for result in incremental_summary_rows:
        file.write(f"\nalpha = {result[0]}\n")
        file.write(f"target reached runs = {result[1]}\n")
        file.write(f"maximum epoch runs = {result[2]}\n")
        file.write(f"diverged runs = {result[3]}\n")
        file.write(f"mean epochs = {result[4]}\n")
        file.write(f"standard deviation = {result[5]}\n")
        file.write(f"minimum = {result[6]}\n")
        file.write(f"maximum = {result[7]}\n")
        file.write(f"median = {result[8]}\n")
        file.write(f"interquartile range = {result[9]}\n")

    file.write("\nPrediction for a 2000 ft2 house with 3 bedrooms\n")
    file.write(f"Predicted price = {predicted_price:.3f} ($1000s)\n")


# -------------------- Figures --------------------

# Raw feature cost plot
plt.figure()
plt.plot(range(1, len(raw_costs) + 1), raw_costs)
plt.yscale("log")
plt.xlabel("Iteration")
plt.ylabel("Cost J (log scale)")
plt.title("Batch Gradient Descent - Raw Features (1 run)")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(FIGURE_FOLDER, "batch_raw_features.png"))
plt.close()

# Scaled feature cost plot
plt.figure()
for alpha, costs in batch_plot_data:
    plt.plot(range(1, len(costs) + 1), costs, label=f"alpha = {alpha}")

plt.yscale("log")
plt.xlabel("Iteration")
plt.ylabel("Cost J (log scale)")
plt.title("Batch Gradient Descent - Scaled Features (3 runs)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(FIGURE_FOLDER, "batch_scaled_features.png"))
plt.close()


# -------------------- Print a short result --------------------

print("The program finished.")
print("All results and figures are saved in the outputs folder.")
print(f"Normal equation theta: {theta_normal}")
print(f"Minimum cost J*: {J_star:.6f}")
print(f"Prediction for the new house: {predicted_price:.3f} ($1000s)")
print(f"Raw feature batch stop reason: {raw_stop}")
print("Check outputs/results.txt and the CSV files for all results.")
