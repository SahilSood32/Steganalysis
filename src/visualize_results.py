import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

def show_results(results):
    df = pd.DataFrame(results)
    df = df.sort_values(by='Accuracy', ascending=False)
    display(df)

    plt.figure(figsize=(10,6))
    plt.bar(df['Model'], df['Accuracy'], color='skyblue')
    plt.title("Model Accuracy Comparison")
    plt.ylabel("Accuracy (%)")
    plt.xticks(rotation=30)
    plt.show()
