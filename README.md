# HIS Root Cause Analysis: Decision Tool (Streamlit prototype)

Project BIS-TD-44-HS No. 218, Hospital Information System. Prototype using synthetic data; all values in EGP.

## Run it on your computer
1. Install Python 3.10 or newer.
2. In this folder: `pip install -r requirements.txt`
3. Start the app: `streamlit run app.py` (it opens in your browser).

## Put it online for free (a link for your presentation)
1. Upload this folder to a public GitHub repository.
2. Go to share.streamlit.io, sign in with GitHub, choose the repository, and set the main file to `app.py`.
3. Click Deploy and copy the link.

## Use your own data
Choose "Upload my own data" in the sidebar and upload a CSV or Excel file with one row per defect.
* Required column: `Root cause`
* Optional columns: `Date`, `HIS module`, `Defect ID`, `IT hours`, `Disruption hours`
* Missing hours are filled from the root-cause table (Advanced assumptions). New root causes are added automatically.
* The Date column sets the years covered, so incidents are converted to a yearly rate (you can override it).
* "Download the data template" gives you the synthetic file as a format example.
* Preventive actions target a root cause by name. Edit the Target cause in Advanced assumptions if your causes have different names.

## Check the numbers
`python -c "import test_model, inspect; [f() for n,f in inspect.getmembers(test_model, inspect.isfunction) if n.startswith('test_')]"`
or `pip install pytest` and run `pytest`. The tests confirm the app reproduces the Excel workbook
(for example NPV EGP 7,466,568 and 240 -> 142.5 incidents a year).

## Files
* `model.py` calculation engine (no web code)
* `app.py` Streamlit interface
* `test_model.py` checks against the workbook

## Limits
Synthetic data and hypothetical assumptions unless you upload your own. Reductions after prevention are a simulated association, not proof of cause.
Liability is expected exposure, not a legal determination. The prototype does not connect to a live HIS.
