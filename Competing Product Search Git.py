from mp_api.client import MPRester
import pandas as pd
import os
import zipfile
from itertools import combinations
from tqdm import tqdm  # for progress bar
from pymatgen.core import Structure

# Define elements in the reaction
elements = ["Elements"]

all_compounds = []
with MPRester("Api Key") as mpr:
    # Include single elements (r=1)
    for r in range(1, len(elements) + 1):
        for element_comb in combinations(elements, r):
            chemsys = '-'.join(element_comb)
            print(f"Searching: {chemsys}")
            docs = mpr.materials.summary.search(
                chemsys=chemsys,
                fields=["material_id", "formula_pretty", "formation_energy_per_atom",
                        "energy_above_hull", "symmetry"],
            )
            all_compounds.extend(docs)

            # Add a small progress indicator
            if len(docs) > 0:
                print(f"  Found {len(docs)} compounds in {chemsys}")

# Convert all collected results to a DataFrame
data = []
for doc in all_compounds:
    data.append({
        "Material ID": doc.material_id,
        "Formula": doc.formula_pretty,
        "Formation Energy (eV/atom)": doc.formation_energy_per_atom,
        "Energy Above Hull (eV/atom)": doc.energy_above_hull,
        "Space Group": doc.symmetry.symbol if hasattr(doc, 'symmetry') and doc.symmetry else None
    })

df = pd.DataFrame(data)

# Remove duplicates based on Formula (keep the one with lowest formation energy)
df = df.loc[df.groupby('Formula')['Formation Energy (eV/atom)'].idxmin()].reset_index(drop=True)

# Check if we got any results
if len(df) == 0:
    print("No materials found! Check your query or API key.")
else:
    # Sort by formation energy (ascending, most stable first)
    df_sorted = df.sort_values(by="Formation Energy (eV/atom)")

    # Save to Excel
    desktop = os.path.join(os.path.expanduser("~"), "FILE PATH")
    save_path = os.path.join(desktop, "FILE NAME.xlsx")
    df_sorted.to_excel(save_path, index=False)

    print(f"Found {len(df)} compounds. Saved to 'FILE NAME.xlsx'.")
    print(df_sorted.head(10))  # Preview top 10 most stable compounds

    # Generate quotation mark and comma separated list
    compound_list = df_sorted['Formula'].tolist()

    # Create the formatted list with quotes and commas
    formatted_list = ',\n'.join([f'"{compound}"' for compound in compound_list])

    # Save the formatted list to a text file
    list_path = os.path.join(desktop, "compound_list1.txt")
    with open(list_path, 'w') as f:
        f.write(formatted_list)

    print(f"\nCompound list saved to: {list_path}")

    # Also save a single-line version (useful for copying directly into code)
    single_line_list = ', '.join([f'"{compound}"' for compound in compound_list])
    single_line_path = os.path.join(desktop, "compound_list_single_line1.txt")
    with open(single_line_path, 'w') as f:
        f.write(single_line_list)

    print(f"Single-line compound list saved to: {single_line_path}")

    # Preview the first 20 compounds in the list
    print("\nPreview of compound list (first 20):")
    preview_list = compound_list[:20]
    preview_formatted = ', '.join([f'"{c}"' for c in preview_list])
    print(preview_formatted + ("..." if len(compound_list) > 20 else ""))

    # Download CIF files and create ZIP archive
    print("\nDownloading CIF files...")
    zip_path = os.path.join(desktop, "FILE NAME.zip")

    with zipfile.ZipFile(zip_path, 'w') as zipf:
        with MPRester("Api Key") as mpr:
            for material_id in tqdm(df_sorted['Material ID'], desc="Downloading CIFs"):
                try:
                    # Get the structure
                    structure = mpr.get_structure_by_material_id(material_id)
                    # Convert to CIF string
                    cif_data = structure.to(fmt="cif")
                    # Create a filename with material_id and formula
                    formula = df_sorted[df_sorted['Material ID'] == material_id]['Formula'].values[0]
                    # Sanitize formula for filename (remove special characters)
                    safe_formula = formula.replace('/', '_').replace('\\', '_').replace(':', '_')
                    filename = f"{material_id}_{safe_formula}.cif"
                    # Add to zip file
                    zipf.writestr(filename, cif_data)
                except Exception as e:
                    print(f"\nFailed to download {material_id}: {str(e)}")

    print(f"\nAll CIF files saved to {zip_path}")

    # Print summary statistics
    print(f"\n{'=' * 50}")
    print("SUMMARY STATISTICS")
    print(f"{'=' * 50}")
    print(f"Total compounds found: {len(df_sorted)}")

    # Count by number of elements
    element_counts = df_sorted['Formula'].apply(lambda x: len(set([c for c in x if c.isalpha() and c.isupper()])))
    print(f"\nBreakdown by number of elements:")
    for n in sorted(element_counts.unique()):
        count = (element_counts == n).sum()
        print(f"  {n} element{'s' if n > 1 else ''}: {count} compounds")

    # Most stable compounds (top 5)
    print(f"\nTop 5 most stable compounds:")
    for i, row in df_sorted.head(5).iterrows():
        print(f"  {row['Formula']}: {row['Formation Energy (eV/atom)']:.3f} eV/atom")