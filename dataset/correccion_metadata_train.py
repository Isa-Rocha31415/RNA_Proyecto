import pandas as pd
import os

df = pd.read_csv("data/Metadata_Train.csv")
archivos_in_metadata = set(df["FileName"].unique())
archivos_audio = [i for i in os.listdir("data/Train_submission/Train_submission")]
archivos_violin = [i for i in archivos_audio if i not in archivos_in_metadata]

df = df[df["Class"] != "Sound_Violin"].copy()

filas = pd.DataFrame(
    {
        "FileName": archivos_violin,
        "Class": ["Sound_Violin"] * len(archivos_violin),
    }
)
df = pd.concat([df[:1400], filas, df[1400:]], ignore_index=True)
df.to_csv("data/Metadata_Train.csv", index=False)