import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

df = pd.read_csv("clinic_appointments.csv")

y = df["no_show"].map({"no-show": 1, "checked-in": 0})
X = df.drop(columns=["no_show"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print("max_depth comparison:")
for depth in (2, 3, 4, 5):
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    model.fit(X_train, y_train)
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    print(f"\nmax_depth={depth}")
    print(f"training accuracy: {accuracy_score(y_train, train_pred):.3f}")
    print(f"test accuracy: {accuracy_score(y_test, test_pred):.3f}")
    print(
        "test precision (class 1): "
        f"{precision_score(y_test, test_pred, pos_label=1, zero_division=0):.3f}"
    )
    print(
        "test recall (class 1): "
        f"{recall_score(y_test, test_pred, pos_label=1, zero_division=0):.3f}"
    )

v1 = DecisionTreeClassifier(max_depth=3, random_state=42)
v1.fit(X_train, y_train)

print("\ntext tree:")
print(export_text(v1, feature_names=list(X.columns)))

fig, ax = plt.subplots(figsize=(14, 7))
plot_tree(
    v1,
    filled=True,
    feature_names=list(X.columns),
    class_names=["checked-in", "no-show"],
    fontsize=9,
    ax=ax,
)
fig.savefig("tree_v1.png", bbox_inches="tight")
plt.close(fig)


def report(name, y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    print(name)
    print(f"TN: {tn}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"TP: {tp}")
    print(f"accuracy: {accuracy:.3f}")
    print(f"precision: {precision:.3f}")
    print(f"recall: {recall:.3f}")


def decide_slot(appointment_dict):
    row = pd.DataFrame([appointment_dict], columns=X_train.columns)
    prediction = int(v1.predict(row)[0])
    leaf_id = int(v1.apply(row)[0])
    decision = "overbook" if prediction == 1 else "hold"
    return decision, leaf_id


def compute_value(tn, fp, fn, tp):
    return tn * 0 + fp * -60 + fn * -120 + tp * 0


baseline_pred = pd.Series(0, index=y_test.index)
v1_test_pred = v1.predict(X_test)

print()
report("Baseline on test set", y_test, baseline_pred)
print()
report("v1 on training set", y_train, v1.predict(X_train))
print()
report("v1 on test set", y_test, v1_test_pred)

appointment_d = {
    "lead_time_days": 21,
    "prior_no_shows": 1,
    "age": 27,
    "distance_miles": 9.5,
    "sms_reminder": 0,
    "new_patient": 1,
    "appointment_hour": 15,
}
appointment_e = {
    "lead_time_days": 3,
    "prior_no_shows": 0,
    "age": 61,
    "distance_miles": 2.0,
    "sms_reminder": 1,
    "new_patient": 0,
    "appointment_hour": 9,
}

decision_d, leaf_d = decide_slot(appointment_d)
decision_e, leaf_e = decide_slot(appointment_e)

print("\nAppointment D:")
print(f"decision: {decision_d}")
print(f"leaf ID: {leaf_d}")

print("\nAppointment E:")
print(f"decision: {decision_e}")
print(f"leaf ID: {leaf_e}")

baseline_tn, baseline_fp, baseline_fn, baseline_tp = confusion_matrix(
    y_test, baseline_pred
).ravel()
v1_tn, v1_fp, v1_fn, v1_tp = confusion_matrix(y_test, v1_test_pred).ravel()

baseline_total = compute_value(baseline_tn, baseline_fp, baseline_fn, baseline_tp)
v1_total = compute_value(v1_tn, v1_fp, v1_fn, v1_tp)

baseline_per_appointment = baseline_total / 120
v1_per_appointment = v1_total / 120

print("\nBaseline test value:")
print(f"total: ${baseline_total:.2f}")
print(f"per appointment: ${baseline_per_appointment:.2f}")
print(f"annual impact (5,000 appointments): ${baseline_per_appointment * 5000:.2f}")

print("\nv1 test value:")
print(f"total: ${v1_total:.2f}")
print(f"per appointment: ${v1_per_appointment:.2f}")
print(f"annual impact (5,000 appointments): ${v1_per_appointment * 5000:.2f}")

print(f"\nNet improvement of v1 over Baseline: ${v1_total - baseline_total:.2f}")
