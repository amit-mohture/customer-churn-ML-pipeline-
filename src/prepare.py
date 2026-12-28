"""Step 1: download the churn data, clean it, save it as data/churn.csv""" 
from pathlib import Path 
from sklearn.datasets import fetch_openml 
OUT = Path("data/churn.csv") 
def main(): 
    frame = fetch_openml(data_id=40701, as_frame=True).frame  # free, no 
    frame = frame.drop_duplicates().reset_index(drop=True) 
    target = frame.columns[-1]  # the last column says who left 
    left = frame[target].astype(str).str.lower().isin(["1", "true", "yes"]) 
    frame = frame.drop(columns=[target]) 
    frame["churn"] = left.astype(int) 
    OUT.parent.mkdir(exist_ok=True) 
    frame.to_csv(OUT, index=False) 
    print(f"Saved {len(frame)} customers to {OUT}") 
    print(f"Share who left: {frame['churn'].mean():.1%}") 
    print("Columns:", list(frame.columns)) 
if __name__ == "__main__": 
    main() 