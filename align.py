import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

'''
Lab, train, test sample should have all same wavenumber indices and also starting and ending values
'''
def interpolate_columnAsWn(source_csv_path, target_csv_path, output_csv_path):
    reference_df = pd.read_csv(target_csv_path, index_col=0)
    target_wavenumbers = np.array([float(col) for col in reference_df.columns])

    v_df = pd.read_csv(source_csv_path)
    source_wavenumbers = v_df["wavenum"].astype(float).values
    subspecies_names = v_df.columns[1:]
    v_data = v_df[subspecies_names].values  # shape [n_wavenum, n_subspecies]

    # interpolate each column (subspecies)
    interpolated = []
    for i in range(v_data.shape[1]):
        f = interp1d(source_wavenumbers, v_data[:, i], kind='linear', bounds_error=False, fill_value=np.nan)
        interpolated_col = f(target_wavenumbers)
        interpolated.append(interpolated_col)
    interpolated_array = np.stack(interpolated, axis=1)

    result_df = pd.DataFrame(interpolated_array, columns=subspecies_names)
    result_df.insert(0, "wavenum", target_wavenumbers)

    result_df.to_csv(output_csv_path, index=False)

    print(f"Saved interpolated V to: {output_csv_path}")
    return result_df



def interpolate_rowAsWn(source_csv_path, target_csv_path, output_csv_path):
    from scipy.interpolate import interp1d
    import pandas as pd
    import numpy as np

    reference_df = pd.read_csv(target_csv_path, index_col=0)
    target_wavenumbers = np.array([float(col) for col in reference_df.columns])

    source_df = pd.read_csv(source_csv_path, dtype={"SampleID": str})  # Ensure SampleID is read as str
    sample_ids = source_df["SampleID"].astype(str).values
    source_wavenumbers = np.array([float(col) for col in source_df.columns[1:]])
    source_data = source_df.iloc[:, 1:].values  # [n_samples, n_wavenumbers]

    interpolated = []
    for row in source_data:
        f = interp1d(source_wavenumbers, row, kind='linear', bounds_error=False, fill_value=np.nan)
        interpolated_row = f(target_wavenumbers)
        interpolated.append(interpolated_row)

    interpolated_array = np.stack(interpolated, axis=0)
    result_df = pd.DataFrame(interpolated_array, columns=[str(w) for w in target_wavenumbers])
    result_df.insert(0, "SampleID", sample_ids)  # SampleID already string

    result_df.to_csv(output_csv_path, index=False)
    print(f"Saved interpolated file to: {output_csv_path}")
    return result_df



#interpolated_V = interpolate_columnAsWn(
#    source_csv_path="./data/V.csv",
#    target_csv_path="./data/larger_dataset_2/improve_filters.csv",
#    output_csv_path="./data/V_interpolated.csv"
#)

interpolated_V = interpolate_rowAsWn(
    source_csv_path="./data/lab_samples/organics_spc.csv",
    target_csv_path="./data/larger_dataset_2/improve_filters.csv",  # the one with desired wavenumbers
    output_csv_path="./data/lab_samples/organics_spc_interpolated.csv"
)





sample_id = "01131"

original_df = pd.read_csv("./data/lab_samples/organics_spc.csv", dtype={"SampleID": str})
interpolated_df = pd.read_csv("./data/lab_samples/organics_spc_interpolated.csv", dtype={"SampleID": str})

original_wavenumbers = np.array([float(c) for c in original_df.columns[1:]])
interpolated_wavenumbers = np.array([float(c) for c in interpolated_df.columns[1:]])

original_spectrum = original_df[original_df["SampleID"] == sample_id].iloc[0, 1:].astype(float).values
interpolated_spectrum = interpolated_df[interpolated_df["SampleID"] == sample_id].iloc[0, 1:].astype(float).values

plt.figure(figsize=(10, 4))
plt.plot(original_wavenumbers, original_spectrum, label="Original")
plt.plot(interpolated_wavenumbers, interpolated_spectrum, label="Interpolated", linestyle='--')
plt.xlabel("Wavenumber")
plt.ylabel("Intensity")
plt.title(f"Spectrum for SampleID {sample_id}")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


subspecies_to_plot = "ammsulf_Dp0"  # or any you want

original = pd.read_csv("./data/V.csv", index_col=0)
interpolated = pd.read_csv("./data/V_interpolated.csv", index_col=0)


import pandas as pd
import matplotlib.pyplot as plt

subspecies_to_plot = "ammsulf_Dp0"

original = pd.read_csv("./data/V.csv")  # DON'T set index_col here
interpolated = pd.read_csv("./data/V_interpolated.csv")

plt.figure(figsize=(10, 4))
plt.plot(original["wavenum"].astype(float), original[subspecies_to_plot], label="Original")
plt.plot(interpolated["wavenum"].astype(float), interpolated[subspecies_to_plot], label="Interpolated", linestyle='--')
plt.xlabel("Wavenumber")
plt.ylabel("Intensity")
plt.title(f"{subspecies_to_plot}: Original vs Interpolated")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
