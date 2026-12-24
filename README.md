# Zippto Night Owl

Dev Patel · India AI Open · Data Analyst (Gen AI)

## Should Zippto keep delivering between midnight and 4 AM?

Test paid delivery with fewer night stores in Hyderabad and Gurugram. Over eight weeks, the 29,343 night deliveries earned ₹48.71 each before store costs. Staffing cost ₹70.23 per order, leaving a loss of ₹21.52 per delivery.

Free delivery increased orders per assigned customer by 14.855%, but reduced variable contribution per assigned customer by ₹12.48. The experiment tested the fee waiver. It cannot establish what would have happened without the night service.

Charging ₹25 and operating 12 of the 16 night stores could turn an eight-week loss of ₹6.32 lakh into a contribution of ₹2.78 lakh if demand holds and shift costs are avoidable. If the frequency lift reverses and half the remaining demand in Hyderabad and Gurugram is lost, the scenario produces a loss of ₹1.47 lakh. Monitor order retention and delivery times before expanding the pilot.

[Report](reports/Zippto_Night_Owl_Report.pdf) · [CFO memo](reports/CFO_Memo.pdf) · [12 answers and queries](results/answers.csv) · [Notebook](analysis.ipynb)

## Run the dashboard

From the project root, use Python 3.12 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app reads four CSVs in `data/processed/` and the tables in `results/`. For the night figures above, select weeks 9–16, the 00–04 hour band, all cities and both experiment groups. The audit and official answer table retain their original scope.

## Reproduce the analysis

To rerun the cleaning and SQL checks, supply the original organizer archive. Replace the example path below with its location. The rebuild writes local raw files, processed CSVs, a SQLite database and analytical results. The two PDFs are static copies.

```sh
python -m pip install -r requirements-dev.txt
python build.py --raw-zip "path/to/zippto_night_owl_v1.1.zip"
python -m pytest -q
```

After the build, run the notebook from the project root with the same Python environment. The SQL in [answers.sql](sql/answers.sql) runs against `data/processed/zippto.db`. The build compares the query results with Pandas calculations. The tests also run against the bundled processed data without the raw archive.

## Analysis notes

- [Methodology](docs/methodology.md) covers cost allocation, experiment design and forecast validation.
- [Data dictionary](docs/data_dictionary.md) defines each order-level field.
- [AI assistance and checks](docs/ai_usage.md) documents errors and how to reproduce the checks.
