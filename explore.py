import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
pd.set_option("display.float_format", "{:.4f}".format)

df = pd.read_csv("clinic_appointments.csv")

print("shape:")
print(df.shape)

print("\ncolumns:")
print(df.columns)

print("\ndescribe:")
print(df.describe())

print("\nno_show value counts:")
print(df["no_show"].value_counts())

print("\nno_show percentages:")
print(df["no_show"].value_counts(normalize=True).mul(100))

is_no_show = df["no_show"].eq("no-show")

print("\nno-show rate by prior_no_shows:")
print(is_no_show.groupby(df["prior_no_shows"]).mean())

print("\nno-show rate by sms_reminder:")
print(is_no_show.groupby(df["sms_reminder"]).mean())
