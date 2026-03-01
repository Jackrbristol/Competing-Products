from mp_api.client import MPRester
from itertools import combinations
from collections import defaultdict
import re
from math import gcd
from functools import reduce
import numpy as np
import pandas as pd
import sympy as sp
from tqdm import tqdm
import time


class StoichiometricEquationGenerator:
    def __init__(self, max_coefficient=10, api_key="API Key"):
        self.element_pattern = re.compile(
            r'([A-Z][a-z]*)(\d*)')  # Uppercase with 0 or more lowercase followed by a number
        self.max_coefficient = max_coefficient
        self.api_key = api_key
        self.energy_cache = {}

    def parse_chemical_formula(self, formula):
        """Parse chemical formula into elements and counts"""
        elements = {}
        pattern = r'([A-Z][a-z]*)(\d*)'
        matches = re.findall(pattern, formula)

        for element, count in matches:
            if count == '':
                count = 1
            else:
                count = int(count)
            elements[element] = elements.get(element, 0) + count

        return elements

    def get_formation_energy(self, formula):
        """Get formation energy per atom from Materials Project with caching"""
        if formula in self.energy_cache:
            return self.energy_cache[formula]

        try:
            with MPRester(self.api_key) as mpr:
                # Parse elements from formula
                elements_dict = self.parse_chemical_formula(formula)
                elements = list(elements_dict.keys())

                if len(elements) == 1:
                    # For single elements, formation energy is 0
                    self.energy_cache[formula] = 0.0
                    return 0.0

                # Search for the compound
                docs = mpr.materials.summary.search(
                    formula=formula,
                    fields=["material_id", "formula_pretty", "formation_energy_per_atom", "energy_above_hull"],
                )

                if docs:
                    # Get the most stable phase (lowest energy above hull)
                    best_doc = min(docs,
                                   key=lambda x: x.energy_above_hull if x.energy_above_hull is not None else float(
                                       'inf'))
                    energy = best_doc.formation_energy_per_atom
                    self.energy_cache[formula] = energy
                    return energy
                else:
                    print(f"Warning: No data found for {formula}")
                    self.energy_cache[formula] = None
                    return None

        except Exception as e:
            print(f"Error fetching data for {formula}: {str(e)}")
            self.energy_cache[formula] = None
            return None

    def calculate_reaction_energy_with_expanded_formula(self, reaction_data):
        """Calculate reaction energy and return both the energy and expanded formula"""
        reactants = reaction_data['reactants']
        products = reaction_data['products']

        total_reactant_energy = 0
        total_product_energy = 0
        total_atoms_reactants = 0
        total_atoms_products = 0
        reactant_terms = []
        product_terms = []

        # Get reactant energy details
        reactant_energy_details = []
        for coeff, formula in reactants:
            energy_per_atom = self.get_formation_energy(formula)
            if energy_per_atom is None:
                return None, None, None, None, None, None

            # Get total atoms in compound
            elements = self.parse_chemical_formula(formula)
            total_atoms = sum(elements.values())

            total_atoms_reactants += coeff * total_atoms
            reactant_energy_details.append({
                'coeff': coeff,
                'formula': formula,
                'energy_per_atom': energy_per_atom,
                'total_atoms': total_atoms
            })

        # Get product energy details
        product_energy_details = []
        for coeff, formula in products:
            energy_per_atom = self.get_formation_energy(formula)
            if energy_per_atom is None:
                return None, None, None, None, None, None

            # Get total atoms in compound
            elements = self.parse_chemical_formula(formula)
            total_atoms = sum(elements.values())

            total_atoms_products += coeff * total_atoms
            product_energy_details.append({
                'coeff': coeff,
                'formula': formula,
                'energy_per_atom': energy_per_atom,
                'total_atoms': total_atoms
            })

        # Calculate total energies and build terms
        for item in reactant_energy_details:
            coeff = item['coeff']
            formula = item['formula']
            energy_per_atom = item['energy_per_atom']
            total_atoms = item['total_atoms']

            compound_energy = coeff * energy_per_atom * total_atoms
            total_reactant_energy += compound_energy

            # Build term for expanded formula
            if coeff > 1:
                reactant_terms.append(f"{coeff}({energy_per_atom:.3f} eV/atom × {total_atoms})")
            else:
                reactant_terms.append(f"({energy_per_atom:.3f} eV/atom × {total_atoms})")

        for item in product_energy_details:
            coeff = item['coeff']
            formula = item['formula']
            energy_per_atom = item['energy_per_atom']
            total_atoms = item['total_atoms']

            compound_energy = coeff * energy_per_atom * total_atoms
            total_product_energy += compound_energy

            # Build term for expanded formula
            if coeff > 1:
                product_terms.append(f"{coeff}({energy_per_atom:.3f} eV/atom × {total_atoms})")
            else:
                product_terms.append(f"({energy_per_atom:.3f} eV/atom × {total_atoms})")

        # Calculate reaction energy
        reaction_energy_total = total_product_energy - total_reactant_energy

        # Calculate per-atom reaction energy
        total_atoms_in_reaction = total_atoms_reactants + total_atoms_products
        if total_atoms_in_reaction > 0:
            reaction_energy_per_atom = reaction_energy_total / total_atoms_in_reaction
        else:
            reaction_energy_per_atom = 0

        # Calculate energy per Ti2AlC precursor (the first reactant in our specific case)
        # Find the coefficient for Ti2AlC in the reactants
        ti2alc_coeff = 0
        for coeff, formula in reactants:
            if formula == 'Ti2AlC':
                ti2alc_coeff = coeff
                break

        # Calculate energy per mole of Ti2AlC precursor
        if ti2alc_coeff > 0:
            energy_per_precursor = reaction_energy_total / ti2alc_coeff
        else:
            energy_per_precursor = None

        # Build expanded formula string
        product_sum = " + ".join(product_terms)
        reactant_sum = " + ".join(reactant_terms)
        expanded_formula = f"({product_sum}) - ({reactant_sum})"

        # Create energy details strings
        reactant_energy_str = "; ".join([f"{item['coeff']}×{item['formula']}: {item['energy_per_atom']:.3f} eV/atom"
                                         for item in reactant_energy_details])
        product_energy_str = "; ".join([f"{item['coeff']}×{item['formula']}: {item['energy_per_atom']:.3f} eV/atom"
                                        for item in product_energy_details])

        return (reaction_energy_total, reaction_energy_per_atom, energy_per_precursor, expanded_formula,
                reactant_energy_str, product_energy_str, total_atoms_in_reaction)

    def parse_formula(self, formula):
        # Remove any coefficient prefix for parsing
        formula = re.sub(r'^\d+', '', formula)

        # Handle nested parentheses
        while '(' in formula:
            start = formula.find('(')
            end = formula.find(')')
            if end == -1:
                break

            subgroup = formula[start + 1:end]
            # Find multiplier after closing parenthesis
            multiplier_str = ''
            i = end + 1
            while i < len(formula) and formula[i].isdigit():
                multiplier_str += formula[i]
                i += 1

            multiplier = int(multiplier_str) if multiplier_str else 1

            # Expand the subgroup
            expanded = ''
            for element, count in self.element_pattern.findall(subgroup):
                count = int(count) if count else 1
                expanded += element + str(count * multiplier)

            formula = formula[:start] + expanded + formula[i:]

        # Parse the final expanded formula
        elements = {}
        for element, count in self.element_pattern.findall(formula):
            count = int(count) if count else 1
            elements[element] = elements.get(element, 0) + count
        return elements

    def solve_stoichiometry_matrix(self, reactants, products):
        """Solve stoichiometry with integer coefficients using sympy"""
        # Parse reactants without coefficients in names
        reactant_forms = [re.sub(r'^\d+', '', r) for r in reactants]
        reactant_coeffs_prefix = [int(re.match(r'^(\d+)', r).group(1)) if re.match(r'^\d+', r) else 1 for r in
                                  reactants]

        reactant_elems = [self.parse_formula(r) for r in reactant_forms]
        product_elems = [self.parse_formula(p) for p in products]

        all_elements = sorted(set().union(*[d.keys() for d in reactant_elems + product_elems]))

        # Build integer matrix - include prefix coefficients
        A = []
        for element in all_elements:
            row = []
            for i, elem_dict in enumerate(reactant_elems):
                row.append(reactant_coeffs_prefix[i] * elem_dict.get(element, 0))
            for elem_dict in product_elems:
                row.append(-elem_dict.get(element, 0))
            A.append(row)

        # Use sympy for exact integer solutions
        A_mat = sp.Matrix(A)

        # Find nullspace basis vectors
        nullspace = A_mat.nullspace()
        valid_solutions = []

        for basis_vec in nullspace:
            if basis_vec:
                # Convert to integers, handling rational numbers
                solution_ints = []
                for x in basis_vec:
                    if hasattr(x, 'as_numer_denom'):
                        num, den = x.as_numer_denom()
                        solution_ints.append(int(num))
                    else:
                        solution_ints.append(int(x))

                # Make all coefficients positive
                if any(x < 0 for x in solution_ints):
                    solution_ints = [abs(x) for x in solution_ints]

                # Simplify by GCD
                non_zero = [x for x in solution_ints if x != 0]
                if non_zero:
                    g = reduce(gcd, non_zero)
                    if int(g) > 0:
                        solution_ints = [x // int(g) for x in solution_ints]

                n_reactants = len(reactants)
                reactant_coeffs = solution_ints[:n_reactants]
                product_coeffs = solution_ints[n_reactants:]

                # Check coefficient limits
                if (all(1 <= coef <= self.max_coefficient for coef in reactant_coeffs) and
                        all(1 <= coef <= self.max_coefficient for coef in product_coeffs)):

                    if self.verify_balance(reactant_forms, products, reactant_coeffs, product_coeffs):
                        valid_solutions.append((reactant_coeffs, product_coeffs))

        if valid_solutions:
            # Return the solution with smallest maximum coefficient
            valid_solutions.sort(key=lambda x: max(max(x[0]), max(x[1])))
            return valid_solutions[0]

        return None, None

    def verify_balance(self, reactants, products, reactant_coeffs, product_coeffs):
        """Verify if the coefficients actually balance the equation"""
        left_elements = defaultdict(int)
        for coef, compound in zip(reactant_coeffs, reactants):
            elems = self.parse_formula(compound)
            for elem, count in elems.items():
                left_elements[elem] += coef * count

        right_elements = defaultdict(int)
        for coef, compound in zip(product_coeffs, products):
            elems = self.parse_formula(compound)
            for elem, count in elems.items():
                right_elements[elem] += coef * count

        # Check for no reactants on product side
        reactant_formulas = set(reactants)
        product_formulas = set(products)
        if reactant_formulas.intersection(product_formulas):
            return False

        # Convert defaultdict to dict for comparison
        return dict(left_elements) == dict(right_elements)

    def generate_reactions(self, left_side, known_compounds, max_products=4):
        reactions = []

        # Parse left side elements and total counts (without coefficient prefixes)
        left_elements_dict = defaultdict(int)
        reactant_forms = []
        reactant_coeffs_prefix = []

        for compound in left_side:
            # Extract coefficient and formula
            match = re.match(r'^(\d*)(.+)', compound)
            if match:
                coeff_str, formula = match.groups()
                coeff = int(coeff_str) if coeff_str else 1
            else:
                coeff = 1
                formula = compound

            reactant_forms.append(formula.strip())
            reactant_coeffs_prefix.append(coeff)

            elems = self.parse_formula(formula.strip())
            for elem, count in elems.items():
                left_elements_dict[elem] += coeff * count

        left_elements_set = set(left_elements_dict.keys())

        # Filter valid compounds more carefully
        valid_compounds = []
        for compound in known_compounds:
            compound = compound.strip()
            elems = self.parse_formula(compound)
            # Check if compound only uses elements from left side
            if set(elems.keys()).issubset(left_elements_set):
                # Don't include reactants as possible products
                if compound not in reactant_forms:
                    valid_compounds.append(compound)

        valid_compounds = sorted(set(valid_compounds))

        print(f"Valid compounds: {len(valid_compounds)}")

        # Try different numbers of products
        for num_products in range(1, max_products + 1):
            print(f"Trying {num_products} products...")
            product_combs_tried = 0
            found_this_round = 0

            for product_comb in combinations(valid_compounds, num_products):
                product_combs_tried += 1
                if product_combs_tried % 5000000000 == 0:
                    print(f"  Tested {product_combs_tried} combinations, found {found_this_round} so far...")

                products = [p.strip() for p in product_comb]

                # Quick element count check
                right_elements = defaultdict(int)
                for compound in products:
                    elems = self.parse_formula(compound)
                    for elem, count in elems.items():
                        right_elements[elem] += count

                # Check if element counts could potentially match
                can_balance = True
                for elem in left_elements_set:
                    left_count = left_elements_dict[elem]
                    right_count = right_elements.get(elem, 0)

                    # If right side has more of an element than left side, impossible
                    if right_count > left_count:
                        can_balance = False
                        break

                if not can_balance:
                    continue

                # Solve stoichiometry - pass the original left_side with coefficients
                reactant_coeffs, product_coeffs = self.solve_stoichiometry_matrix(left_side, products)

                if reactant_coeffs and product_coeffs:
                    # Ensure all coefficients are within limits
                    if (all(1 <= coef <= self.max_coefficient for coef in reactant_coeffs) and
                            all(1 <= coef <= self.max_coefficient for coef in product_coeffs)):

                        reaction = {
                            'reactants': list(zip(reactant_coeffs, reactant_forms)),
                            'products': list(zip(product_coeffs, products)),
                            'balanced': True,
                            'num_products': num_products  # Add number of products to reaction data
                        }

                        # Create canonical reaction string for duplicate checking
                        reaction_str = self.create_canonical_reaction_string(reaction)

                        # Check if this exact reaction already exists
                        if not any(self.create_canonical_reaction_string(r) == reaction_str for r in reactions):
                            reactions.append(reaction)
                            found_this_round += 1

            print(f"  Found {found_this_round} reactions with {num_products} products")

        return reactions

    def format_reaction(self, reaction):
        """Format reaction as string"""
        reactants = ' + '.join([f"{coef if coef != 1 else ''}{formula}"
                                for coef, formula in reaction['reactants']])
        products = ' + '.join([f"{coef if coef != 1 else ''}{formula}"
                               for coef, formula in reaction['products']])
        return f"{reactants} → {products}"

    def create_canonical_reaction_string(self, reaction):
        """Create a canonical string representation for duplicate checking"""
        # Sort reactants and products by formula name for consistent ordering
        reactants_sorted = sorted(reaction['reactants'], key=lambda x: x[1])
        products_sorted = sorted(reaction['products'], key=lambda x: x[1])

        # Format with coefficients always included for exact matching
        reactants_str = '+'.join([f"{coef}{formula}" for coef, formula in reactants_sorted])
        products_str = '+'.join([f"{coef}{formula}" for coef, formula in products_sorted])

        return f"{reactants_str}→{products_str}"


def remove_duplicate_reactions(reactions):
    """Remove duplicate reactions based on canonical string representation"""
    generator = StoichiometricEquationGenerator(max_coefficient=10)
    seen = set()
    unique_reactions = []

    for reaction in reactions:
        canonical_str = generator.create_canonical_reaction_string(reaction)
        if canonical_str not in seen:
            seen.add(canonical_str)
            unique_reactions.append(reaction)

    print(f"Removed {len(reactions) - len(unique_reactions)} duplicate reactions")
    return unique_reactions


def calculate_energies_for_reactions(reactions, generator):
    """Calculate reaction energies for all reactions"""
    print(f"\nCalculating reaction energies for {len(reactions)} reactions...")

    enriched_reactions = []
    missing_energies = []

    for i, reaction_data in enumerate(tqdm(reactions, desc="Calculating energies")):
        # Format the reaction string
        reaction_str = generator.format_reaction(reaction_data)

        # Calculate reaction energy - note: returns 7 values now
        (reaction_energy_total, reaction_energy_per_atom, energy_per_precursor, expanded_formula,
         reactant_energy_str, product_energy_str,
         total_atoms) = generator.calculate_reaction_energy_with_expanded_formula(reaction_data)

        # Check if all energies were found
        if (reaction_energy_total is not None and
                reaction_energy_per_atom is not None and
                expanded_formula is not None):

            enriched_data = {
                'formatted': reaction_str,
                'reaction_energy_total': reaction_energy_total,
                'reaction_energy_per_atom': reaction_energy_per_atom,
                'energy_per_precursor': energy_per_precursor,  # This is the new field
                'expanded_formula': expanded_formula,
                'reactant_energy_details': reactant_energy_str,
                'product_energy_details': product_energy_str,
                'total_atoms': total_atoms,
                'x_coeff': reaction_data.get('x_coeff', 0),
                'y_coeff': reaction_data.get('y_coeff', 0),
                'num_products': reaction_data.get('num_products', 0)
            }
            enriched_reactions.append(enriched_data)
        else:
            missing_energies.append(reaction_str)

    if missing_energies:
        print(f"\nWarning: Could not calculate energies for {len(missing_energies)} reactions")
        if len(missing_energies) <= 10:
            print("Reactions with missing energy data:")
            for rxn in missing_energies[:10]:
                print(f"  - {rxn}")

    return enriched_reactions


def save_reactions_to_excel(enriched_reactions, filename="FILE NAME.xlsx"):
    """Save all reactions with energy data to an Excel file, with separate tabs by number of products"""
    if not enriched_reactions:
        print("No reactions to save.")
        return

    # Create a DataFrame with all reactions
    data = []
    for rxn in enriched_reactions:
        # Convert energy values to float if they're not None
        energy_per_precursor = rxn['energy_per_precursor']
        if energy_per_precursor is not None:
            energy_per_precursor = float(energy_per_precursor)

        data.append({
            'Reaction': rxn['formatted'],
            'Reaction Energy (eV/rxn)': float(rxn['reaction_energy_total']) if rxn[
                                                                                   'reaction_energy_total'] is not None else None,
            'Reaction Energy (eV/atom)': float(rxn['reaction_energy_per_atom']) if rxn[
                                                                                       'reaction_energy_per_atom'] is not None else None,
            'Energy per Ti2AlC (eV/mol)': energy_per_precursor,
            'Expanded Formula': rxn['expanded_formula'],
            'Reactant eV/atom': rxn['reactant_energy_details'],
            'Product eV/atom': rxn['product_energy_details'],
            'x_coeff': rxn['x_coeff'],
            'y_coeff': rxn['y_coeff'],
            'Num Products': rxn['num_products'],
            'Total Atoms': rxn['total_atoms']
        })

    df_all = pd.DataFrame(data)

    # Convert numeric columns to proper numeric types, coercing errors to NaN
    numeric_columns = ['Reaction Energy (eV/rxn)', 'Reaction Energy (eV/atom)',
                       'Energy per Ti2AlC (eV/mol)', 'Total Atoms']
    for col in numeric_columns:
        df_all[col] = pd.to_numeric(df_all[col], errors='coerce')

    # Sort by reaction energy (ascending - most negative first)
    df_all = df_all.sort_values('Reaction Energy (eV/rxn)', na_position='last')

    # Save to Excel with multiple sheets
    with pd.ExcelWriter(filename, engine='openpyxl') as writer:
        # Main sheet with all data
        df_all.to_excel(writer, sheet_name='All Reactions', index=False)

        # Create separate sheets for each number of products
        product_counts = sorted(df_all['Num Products'].unique())

        for num_products in product_counts:
            sheet_name = f'{num_products} Product{"s" if num_products > 1 else ""}'

            # Filter reactions with this number of products
            df_filtered = df_all[df_all['Num Products'] == num_products].copy()

            # Sort by energy per precursor for this sheet (only if column has numeric values)
            if not df_filtered['Energy per Ti2AlC (eV/mol)'].isna().all():
                df_filtered = df_filtered.sort_values('Energy per Ti2AlC (eV/mol)', na_position='last')

            # Write to sheet
            df_filtered.to_excel(writer, sheet_name=sheet_name, index=False)

        # Summary sheet
        summary_data = []

        # Overall statistics
        summary_data.append(['Metric', 'Value', ''])
        summary_data.append(['Total Reactions', len(df_all), ''])
        summary_data.append(['Average Energy (eV/rxn)', df_all['Reaction Energy (eV/rxn)'].mean(), ''])
        summary_data.append(['Average Energy (eV/atom)', df_all['Reaction Energy (eV/atom)'].mean(), ''])
        summary_data.append(['Average Energy per Ti2AlC (eV/mol)', df_all['Energy per Ti2AlC (eV/mol)'].mean(), ''])
        summary_data.append(['Min Energy (eV/rxn)', df_all['Reaction Energy (eV/rxn)'].min(), ''])
        summary_data.append(['Max Energy (eV/rxn)', df_all['Reaction Energy (eV/rxn)'].max(), ''])
        summary_data.append(['', '', ''])

        # Statistics by number of products
        summary_data.append(['Statistics by Number of Products', '', ''])
        summary_data.append(['Num Products', 'Count', 'Avg Energy per Ti2AlC (eV/mol)'])

        for num_products in product_counts:
            df_subset = df_all[df_all['Num Products'] == num_products]
            avg_energy = df_subset['Energy per Ti2AlC (eV/mol)'].mean()
            summary_data.append([
                num_products,
                len(df_subset),
                avg_energy if not pd.isna(avg_energy) else 'N/A'
            ])

        summary_df = pd.DataFrame(summary_data)
        summary_df.to_excel(writer, sheet_name='Summary', index=False, header=False)

        # Top 10 most exothermic reactions (by energy per precursor) - only if we have valid numeric data
        valid_energy_data = df_all.dropna(subset=['Energy per Ti2AlC (eV/mol)'])
        if not valid_energy_data.empty:
            top_exothermic = valid_energy_data.nsmallest(min(10, len(valid_energy_data)), 'Energy per Ti2AlC (eV/mol)')[
                ['Reaction', 'Energy per Ti2AlC (eV/mol)', 'Reaction Energy (eV/rxn)', 'Num Products']
            ].copy()
            top_exothermic.to_excel(writer, sheet_name='Top 10 Exothermic', index=False)

    print(f"Saved {len(enriched_reactions)} reactions with energy data to {filename}")
    print(f"Average reaction energy: {df_all['Reaction Energy (eV/rxn)'].mean():.3f} eV/rxn")
    print(f"Average energy per Ti2AlC: {df_all['Energy per Ti2AlC (eV/mol)'].mean():.3f} eV/mol")
    print(f"Most exothermic per Ti2AlC: {df_all['Energy per Ti2AlC (eV/mol)'].min():.3f} eV/mol")
    print(f"Most endothermic per Ti2AlC: {df_all['Energy per Ti2AlC (eV/mol)'].max():.3f} eV/mol")
    print(f"Reactions grouped into {len(product_counts)} tabs by number of products")


def main():
    # Set max coefficient to 5 as per your requirement
    API_KEY = "API Key"
    generator = StoichiometricEquationGenerator(max_coefficient=10, api_key=API_KEY)

    # Define the range of coefficients you want to test (1 to 5)
    max_x = 10
    max_y = 10

    known_compounds = [
        "Elements"
    ]

    # Time the entire process
    total_start_time = time.time()
    total_reactions = 0

    # List to store all reactions for Excel export
    all_reactions = []

    # Loop through all combinations of coefficients (1 to max)
    for x in range(1, max_x + 1):
        for y in range(1, max_y + 1):
            if gcd(x, y) != 1:
                continue  # skip scaled duplicates

            left_side = [f'{x}Ti2AlC', f'{y}ZnCl2']

            print(f"\n{'=' * 60}")
            print(f"Testing: {' + '.join(left_side)}")
            print(f"{'=' * 60}")

            start_time = time.time()
            reactions = generator.generate_reactions(left_side, known_compounds, max_products=4)
            end_time = time.time()

            total_reactions += len(reactions)

            print(f"Generated {len(reactions)} reactions in {end_time - start_time:.2f} seconds")

            if reactions:
                print(f"\nFound {len(reactions)} balanced reactions for {x}Ti2AlC + {y}ZnCl2:")
                for i, reaction in enumerate(reactions, 1):
                    formatted_reaction = generator.format_reaction(reaction)
                    print(f"{i}. {formatted_reaction}")

                    # Store reaction with additional metadata for Excel
                    reaction_data = {
                        'reactants': reaction['reactants'],
                        'products': reaction['products'],
                        'balanced': reaction['balanced'],
                        'formatted': formatted_reaction,
                        'x_coeff': x,
                        'y_coeff': y,
                        'num_products': reaction['num_products']
                    }
                    all_reactions.append(reaction_data)

            else:
                print(f"No balanced reactions found for {x}Ti2AlC + {y}ZnCl2")

    total_end_time = time.time()
    print(f"\n{'=' * 60}")
    print(f"SUMMARY: Generated {total_reactions} total reactions in {total_end_time - total_start_time:.2f} seconds")
    print(f"Tested all combinations from 1 to {max_x} for Ti2AlC and 1 to {max_y} for ZnCl2")
    print(f"{'=' * 60}")

    # Calculate reaction energies
    if all_reactions:
        # First remove duplicates
        unique_reactions = remove_duplicate_reactions(all_reactions)

        # Calculate energies for unique reactions
        enriched_reactions = calculate_energies_for_reactions(unique_reactions, generator)

        # Save reactions with energy data to Excel
        if enriched_reactions:
            save_reactions_to_excel(enriched_reactions, "FILE NAME.xlsx")
        else:
            print("No reactions with complete energy data to save.")
    else:
        print("No reactions were generated to save.")

if __name__ == "__main__":
    main()