import os
import io
import streamlit as st
import pandas as pd
from src.recommender.budget import recommend_budget
from src.utils.io import get_project_paths
from main import run_generate, run_preprocess, run_train

st.set_page_config(page_title="Student Budget Planner", page_icon="💸", layout="centered")

st.title("AI-Powered Financial Planning for Students 💸")
st.write("Predict monthly expenses and get a recommended budget.")

with st.sidebar:
	st.header("Inputs")
	monthly_income = st.number_input("Monthly Income ($)", min_value=0.0, value=1000.0, step=50.0)
	part_time_job = st.selectbox("Part-time Job", options=[0, 1], index=1)
	scholarship = st.selectbox("Scholarship", options=[0, 1], index=0)
	age = st.slider("Age", min_value=17, max_value=35, value=21)
	city_tier = st.selectbox("City Tier", options=[1, 2, 3], index=0)
	roommates = st.selectbox("Roommates", options=[0, 1, 2, 3], index=1)
	month_index = st.slider("Month Index (1-12)", min_value=1, max_value=12, value=1)
	savings_rate = st.slider("Savings Rate", min_value=0.0, max_value=0.5, value=0.1, step=0.01)
	min_buffer = st.number_input("Min Buffer ($)", min_value=0.0, value=50.0, step=10.0)

paths = get_project_paths()

col1, col2 = st.columns(2)
with col1:
	train_if_needed = st.button("Quick-Train Models (Demo)")
with col2:
	recommend_now = st.button("Recommend Budget")

if train_if_needed:
	with st.spinner("Generating, preprocessing, and training (quick mode)..."):
		raw = run_generate(200, 12)
		processed_path, categories = run_preprocess(raw)
		run_train(processed_path, categories)
	st.success("Models trained and ready.")

if recommend_now:
	features = {
		"monthly_income": monthly_income,
		"part_time_job": int(part_time_job),
		"scholarship": int(scholarship),
		"age": int(age),
		"city_tier": int(city_tier),
		"roommates": int(roommates),
		"month_index": int(month_index),
	}
	recs = recommend_budget(features, savings_rate=savings_rate, min_buffer=min_buffer)
	if recs:
		st.subheader("Recommended Monthly Budget")
		df = pd.DataFrame({"category": list(recs.keys()), "amount": list(recs.values())}).sort_values("amount", ascending=False)
		st.bar_chart(df.set_index("category"))
		st.dataframe(df, hide_index=True)
		st.success(f"Total recommended spending: ${df.amount.sum():.2f}. Savings target: ${(monthly_income*savings_rate):.2f}")

		csv = df.to_csv(index=False).encode("utf-8")
		st.download_button("Download CSV", data=csv, file_name="budget_recommendation.csv", mime="text/csv")
	else:
		st.warning("Train models first or use Quick-Train for better recommendations.")
