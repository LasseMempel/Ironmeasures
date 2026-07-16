import pandas as pd
import numpy as np
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# File paths
csv_path = "/home/mempellaenger/repos/Ironmeasures/Metallwerkstatt.csv"
keywords_path = "/home/mempellaenger/repos/Ironmeasures/Key Words.csv"
output_dir = "/home/mempellaenger/repos/Ironmeasures"

# Configuration
words_around_match = 3  # Number of words to show before and after match
eisen_filter_column = "Gegenstand"
search_column = "Freitext"
date_column = "Beginn"
id_column = "WerkblattID"

# Related keywords that indicate iron-related items (but not containing "eisen")
RELATED_KEYWORDS = [
    'schwert', 'messer', 'lanzenspitze', 'schnalle', 'sporn',
    'feuerstahl', 'helm', 'schildbuckel', 'sax', 'scramasax', 'beschlag'
]

def load_keywords(keywords_path):
    """Load keywords from CSV and parse into groups with their terms."""
    df = pd.read_csv(keywords_path)
    keyword_groups = {}
    
    for _, row in df.iterrows():
        group = row['Group']
        # Split by semicolon, strip whitespace, convert to lowercase
        terms = [term.strip().lower() for term in str(row['Search Term']).split(';')]
        terms = [term for term in terms if term]  # Remove empty strings
        keyword_groups[group] = terms
    
    return keyword_groups

def format_group_label(group, terms):
    """Format group label with keywords for legend."""
    return f"{group} ({', '.join(terms)})"

def extract_year(date_string):
    """Extract year from ISO format date string like '1993-08-27T00:00:00Z'."""
    if pd.isna(date_string) or not date_string:
        return None
    try:
        # Extract year from ISO format
        match = re.match(r'(\d{4})-', str(date_string))
        if match:
            return int(match.group(1))
    except:
        raise ValueError(f"Invalid date format: {date_string}")
        return None
    return None

def determine_iron_status(row):
    """Determine if a row is iron-related.
    
    Returns:
        "true" - if "eisen" appears in Gegenstand or Freitext
        "related" - if any related keyword appears (but not "eisen")
        "false" - if neither condition applies
    """
    gegenstand = str(row.get(eisen_filter_column, '')).lower() if pd.notna(row.get(eisen_filter_column)) else ''
    freitext = str(row.get(search_column, '')).lower() if pd.notna(row.get(search_column)) else ''
    
    combined_text = gegenstand + ' ' + freitext
    
    # Check for "eisen" first (takes priority)
    if 'eisen' in combined_text:
        return "true"
    
    # Check for related keywords
    for keyword in RELATED_KEYWORDS:
        if keyword in combined_text:
            return "related"
    
    return "false"

def get_text_snippet(text, match_start, match_end, words_around=3):
    """Extract a snippet of text with specified words before and after the match.
    
    Uses Markdown bold highlighting for the matched term: **term**
    Preserves word boundaries to avoid splitting words awkwardly.
    """
    # Get the matched term
    matched_term = text[match_start:match_end]
    
    # Find word boundaries for better context extraction
    # Look for the start of the word containing the match
    word_start = match_start
    while word_start > 0 and text[word_start - 1] not in ' \n\t.,;:!?':
        word_start -= 1
    
    # Look for the end of the word containing the match
    word_end = match_end
    while word_end < len(text) and text[word_end] not in ' \n\t.,;:!?':
        word_end += 1
    
    # Build the highlighted word with prefix and suffix preserved
    # e.g., "geschliffen" with match "schliff" becomes "ge**schliff**en"
    prefix = text[word_start:match_start]
    suffix = text[match_end:word_end]
    highlighted_word = f"{prefix}**{matched_term}**{suffix}"
    
    # Now get words before and after the full word context
    before_text = text[:word_start]
    after_text = text[word_end:]
    
    # Tokenize by splitting on whitespace
    before_tokens = before_text.split()
    after_tokens = after_text.split()
    
    # Get the specified number of words around
    snippet_before = ' '.join(before_tokens[-words_around:]) if before_tokens else ''
    snippet_after = ' '.join(after_tokens[:words_around]) if after_tokens else ''
    
    # Combine into snippet with Markdown bold highlighting
    if snippet_before and snippet_after:
        snippet = f"{snippet_before} {highlighted_word} {snippet_after}"
    elif snippet_before:
        snippet = f"{snippet_before} {highlighted_word}"
    elif snippet_after:
        snippet = f"{highlighted_word} {snippet_after}"
    else:
        snippet = highlighted_word
    
    return snippet

def find_keyword_matches(df, keyword_groups, words_around=3):
    """Find all keyword matches in the dataframe and return detailed hits."""
    hits = []
    
    for _, row in df.iterrows():
        freitext = str(row[search_column]).lower() if pd.notna(row[search_column]) else ''
        year = extract_year(row[date_column])
        werkblattid = row[id_column]
        iron_status = determine_iron_status(row)
        
        if not freitext or year is None:
            continue
        
        # Track which groups have matches for this report
        group_matches = {}  # group -> list of matched terms
        
        for group, terms in keyword_groups.items():
            for term in terms:
                # Find all occurrences of this term in the text
                start = 0
                while True:
                    pos = freitext.find(term, start)
                    if pos == -1:
                        break
                    
                    # Found a match
                    matched_term = term
                    snippet = get_text_snippet(freitext, pos, pos + len(term), words_around)
                    
                    if group not in group_matches:
                        group_matches[group] = []
                    group_matches[group].append({
                        'term': matched_term,
                        'snippet': snippet
                    })
                    
                    start = pos + 1  # Move past this match to find overlapping matches
        
        # Add a hit record for each group that had at least one match
        for group, matches in group_matches.items():
            # Combine all matched terms for this group
            matched_terms = list(set([m['term'] for m in matches]))
            # Combine snippets (show first few matches)
            snippets = [m['snippet'] for m in matches[:3]]  # Show up to 3 snippets
            combined_snippet = ' | '.join(snippets)
            
            hits.append({
                'WerkblattID': werkblattid,
                'year': year,
                'group': group,
                'matched_terms': '; '.join(sorted(matched_terms)),
                'snippet': combined_snippet,
                'iron': iron_status
            })
    
    return pd.DataFrame(hits)

def aggregate_by_year_group(hits_df, keyword_groups=None):
    """Aggregate hits by year and group, counting 1 per report per group.
    
    Ensures all year-group combinations are present, filling missing ones with 0.
    """
    if hits_df.empty:
        return pd.DataFrame(columns=['year', 'group', 'count'])
    
    # Group by year and group, count unique reports
    aggregated = hits_df.groupby(['year', 'group']).size().reset_index(name='count')
    
    # Create complete grid of all year × group combinations
    if keyword_groups:
        all_years = sorted(hits_df['year'].unique())
        all_groups = list(keyword_groups.keys())
        
        # Create cartesian product of all years and all groups
        full_grid = pd.MultiIndex.from_product(
            [all_years, all_groups],
            names=['year', 'group']
        ).to_frame(index=False)
        
        # Merge with actual counts, filling missing with 0
        aggregated = full_grid.merge(aggregated, on=['year', 'group'], how='left')
        aggregated['count'] = aggregated['count'].fillna(0).astype(int)
    
    return aggregated

def create_earliest_occurrence_csv(hits_df, df, output_path, min_year=1900):
    """Create CSV with earliest occurrence for each keyword group.
    
    Columns:
    - Werkblatt ID
    - year/date
    - Gegenstand
    - group
    - matched term
    - relevant Freitext snippet
    - iron true/false/related
    
    Args:
        hits_df: DataFrame with keyword hits
        df: Original dataframe for Gegenstand lookup
        output_path: Path to save the CSV
        min_year: Minimum year to include (filters out misdated entries)
    """
    if hits_df.empty:
        # Create empty file with correct columns
        earliest_df = pd.DataFrame(columns=[
            'WerkblattID', 'year', 'Gegenstand', 'group', 
            'matched_term', 'freitext_snippet', 'iron'
        ])
        earliest_df.to_csv(output_path, index=False)
        print(f"    Created empty earliest occurrence file: {output_path}")
        return
    
    # Filter out years before min_year
    hits_df_filtered = hits_df[hits_df['year'] >= min_year].copy()
    if hits_df_filtered.empty:
        earliest_df = pd.DataFrame(columns=[
            'WerkblattID', 'year', 'Gegenstand', 'group', 
            'matched_term', 'freitext_snippet', 'iron'
        ])
        earliest_df.to_csv(output_path, index=False)
        print(f"    Created empty earliest occurrence file (no data after year filter): {output_path}")
        return
    
    # Get the original dataframe for Gegenstand lookup
    df_lookup = df.set_index(id_column)
    
    earliest_records = []
    
    # For each group, find the earliest occurrence
    for group in hits_df_filtered['group'].unique():
        group_hits = hits_df_filtered[hits_df_filtered['group'] == group].copy()
        
        # Sort by year to get earliest first
        group_hits = group_hits.sort_values('year')
        
        # Get the earliest record
        earliest = group_hits.iloc[0]
        
        # Get Gegenstand from original dataframe
        gegenstand = ''
        werkblatt_id = earliest['WerkblattID']
        if pd.notna(werkblatt_id) and werkblatt_id in df_lookup.index:
            gegenstand_value = df_lookup.loc[werkblatt_id, 'Gegenstand']
            # Ensure we get a scalar value, not a Series
            if isinstance(gegenstand_value, pd.Series):
                gegenstand = gegenstand_value.iloc[0] if len(gegenstand_value) > 0 else ''
            else:
                gegenstand = str(gegenstand_value) if pd.notna(gegenstand_value) else ''
        
        # Get the first matched term from the matched_terms string
        matched_term = earliest['matched_terms'].split(';')[0].strip() if earliest['matched_terms'] else ''
        
        earliest_records.append({
            'WerkblattID': werkblatt_id,
            'year': earliest['year'],
            'Gegenstand': gegenstand,
            'group': group,
            'matched_term': matched_term,
            'freitext_snippet': earliest['snippet'],
            'iron': earliest['iron']
        })
    
    earliest_df = pd.DataFrame(earliest_records)
    earliest_df.to_csv(output_path, index=False)
    print(f"    Created earliest occurrence file: {output_path}")

def create_plot(aggregated_df, output_path, min_year=1900, keyword_groups=None):
    """Create a seaborn line plot of keyword occurrences over time."""
    if aggregated_df.empty:
        print("No data to plot")
        return
    
    # Filter out years before min_year for better visualization
    filtered_df = aggregated_df[aggregated_df['year'] >= min_year].copy()
    if filtered_df.empty:
        print(f"No data to plot after filtering years before {min_year}")
        return
    
    # Filter to only include groups that have at least one non-zero count
    # (but keep all rows including zeros for those groups)
    groups_with_hits = filtered_df[filtered_df['count'] > 0]['group'].unique()
    if len(groups_with_hits) == 0:
        print("No data to plot after filtering groups with zero hits")
        return
    filtered_df = filtered_df[filtered_df['group'].isin(groups_with_hits)].copy()
    
    # Create mapping of group to formatted label with keywords
    if keyword_groups:
        label_map = {
            group: format_group_label(group, terms)
            for group, terms in keyword_groups.items()
        }
        filtered_df['group_label'] = filtered_df['group'].map(label_map)
    else:
        filtered_df['group_label'] = filtered_df['group']
    
    # Set seaborn style
    sns.set_style("whitegrid")
    
    # Create figure with wider size for better readability
    plt.figure(figsize=(18, 7))
    
    # Create line plot with hue for groups (using filtered data)
    sns.lineplot(
        data=filtered_df,
        x='year',
        y='count',
        hue='group_label',
        marker='o',
        linewidth=2,
        markers=True
    )
    
    # Customize plot
    plt.xlabel('Year', fontsize=12)
    plt.ylabel('Number of Reports', fontsize=12)
    plt.title('Keyword Group Occurrences Over Time', fontsize=14)
    
    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45)
    
    # Place legend inside the plot area in the upper right (where there's less data)
    plt.legend(
        title='Keyword Groups',
        bbox_to_anchor=(0.98, 0.98),
        loc='upper right',
        fontsize=6,
        title_fontsize=9,
        frameon=True,
        fancybox=True,
        shadow=False
    )
    
    # Adjust layout to make room for legend
    plt.tight_layout()
    
    # Save plot
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to: {output_path}")

def create_group_subplots(aggregated_df, output_path, min_year=1900, keyword_groups=None):
    """Create a grid of subplots, one for each keyword group."""
    if aggregated_df.empty:
        print("No data to plot")
        return
    
    # Filter out years before min_year
    filtered_df = aggregated_df[aggregated_df['year'] >= min_year].copy()
    if filtered_df.empty:
        print(f"No data to plot after filtering years before {min_year}")
        return
    
    # Filter to only include groups that have at least one non-zero count
    # (but keep all rows including zeros for those groups)
    groups_with_hits = filtered_df[filtered_df['count'] > 0]['group'].unique()
    if len(groups_with_hits) == 0:
        print("No data to plot after filtering groups with zero hits")
        return
    filtered_df = filtered_df[filtered_df['group'].isin(groups_with_hits)].copy()
    
    # Get unique groups (only groups with hits)
    groups = filtered_df['group'].unique()
    n_groups = len(groups)
    
    if n_groups == 0:
        return
    
    # Calculate symmetrical grid dimensions
    n_cols = int(np.ceil(np.sqrt(n_groups)))
    n_rows = int(np.ceil(n_groups / n_cols))
    
    # Create figure with subplots
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    
    # Handle case of single subplot
    if n_groups == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)
    
    # Flatten axes for easier iteration
    axes_flat = axes.flatten()
    
    # Create label mapping if keyword_groups provided
    if keyword_groups:
        label_map = {
            group: format_group_label(group, terms)
            for group, terms in keyword_groups.items()
        }
    else:
        label_map = {group: group for group in groups}
    
    # Create a line plot for each group
    for idx, group in enumerate(groups):
        ax = axes_flat[idx]
        group_data = filtered_df[filtered_df['group'] == group]
        
        # Get formatted label
        group_label = label_map.get(group, group)
        
        # Plot the line
        sns.lineplot(
            data=group_data,
            x='year',
            y='count',
            ax=ax,
            marker='o',
            linewidth=2
        )
        
        # Customize subplot
        ax.set_xlabel('Year', fontsize=10)
        ax.set_ylabel('Number of Reports', fontsize=10)
        ax.set_title(group_label, fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    # Hide any unused subplots
    for idx in range(n_groups, len(axes_flat)):
        axes_flat[idx].set_visible(False)
    
    # Adjust layout
    plt.tight_layout()
    
    # Save plot
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Group subplots saved to: {output_path}")

def create_stacked_area_plot(aggregated_df, output_path, min_year=1900, keyword_groups=None):
    """Create a stacked area plot showing all groups over time."""
    if aggregated_df.empty:
        print("No data to plot")
        return
    
    # Filter out years before min_year
    filtered_df = aggregated_df[aggregated_df['year'] >= min_year].copy()
    if filtered_df.empty:
        print(f"No data to plot after filtering years before {min_year}")
        return
    
    # Pivot data: years as index, groups as columns, counts as values
    # Use groupby + unstack to properly handle aggregation and fill NaN with 0
    pivot_df = filtered_df.groupby(['year', 'group'])['count'].sum().unstack(fill_value=0)
    pivot_df = pivot_df.sort_index()
    
    # Ensure year index is integer (not float)
    pivot_df.index = pivot_df.index.astype(int)
    
    # Filter out groups that have all zeros (no hits at all)
    groups_with_hits = pivot_df.columns[(pivot_df > 0).any()]
    pivot_df = pivot_df[groups_with_hits]
    
    if pivot_df.empty or pivot_df.shape[1] == 0:
        print("No data to plot after filtering groups with zero hits")
        return
    
    # Get group order and labels (only groups with hits)
    groups = pivot_df.columns.tolist()
    
    # Create label mapping if keyword_groups provided
    if keyword_groups:
        label_map = {
            group: format_group_label(group, terms)
            for group, terms in keyword_groups.items()
        }
        labels = [label_map.get(group, group) for group in groups]
    else:
        labels = groups
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 7))
    
    # Create stacked area plot
    colors = plt.cm.Set3(np.linspace(0, 1, len(groups)))
    ax.stackplot(
        pivot_df.index,
        pivot_df.values.T,
        labels=labels,
        colors=colors,
        alpha=0.8
    )
    
    # Customize plot
    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel('Number of Reports', fontsize=12)
    ax.set_title('Keyword Group Occurrences Over Time (Stacked)', fontsize=14)
    
    # Add legend
    ax.legend(
        title='Keyword Groups',
        loc='upper left',
        fontsize=8,
        title_fontsize=10,
        frameon=True,
        fancybox=True
    )
    
    # Add grid
    ax.grid(True, alpha=0.3, axis='y')
    
    # Adjust layout
    plt.tight_layout()
    
    # Save plot
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Stacked area plot saved to: {output_path}")

def main():
    print("="*60)
    print("KEYWORD ANALYSIS SCRIPT")
    print("="*60)
    
    # Step 1: Load data
    print("\n[1] Loading data...")
    df = pd.read_csv(csv_path, on_bad_lines='skip', sep=',')
    df = df.fillna('')
    print(f"    Loaded {len(df)} reports from Metallwerkstatt.csv")
    
    keyword_groups = load_keywords(keywords_path)
    print(f"    Loaded {len(keyword_groups)} keyword groups:")
    for group, terms in keyword_groups.items():
        print(f"      - {group}: {', '.join(terms)}")
    
    # Step 2: Find keyword matches on FULL dataframe (not filtered)
    print(f"\n[2] Searching for keywords in '{search_column}'...")
    hits_df = find_keyword_matches(df, keyword_groups, words_around=words_around_match)
    print(f"    Found {len(hits_df)} keyword matches across {hits_df['WerkblattID'].nunique() if not hits_df.empty else 0} reports")
    
    # Step 3: Save detailed hits (with iron column)
    hits_output_path = f"{output_dir}/keyword_hits.csv"
    hits_df.to_csv(hits_output_path, index=False)
    print(f"\n[3] Saved detailed hits to: {hits_output_path}")
    
    # Step 4: Create earliest occurrence CSV
    print("\n[4] Creating earliest occurrence CSV...")
    earliest_output_path = f"{output_dir}/earliest_occurrence_by_group.csv"
    create_earliest_occurrence_csv(hits_df, df, earliest_output_path)
    
    # Step 5: Filter for iron-related rows (true or related) before aggregation
    print("\n[5] Filtering for iron-related rows (true/related)...")
    if not hits_df.empty:
        iron_mask = hits_df['iron'].isin(['true', 'related'])
        hits_df_iron = hits_df[iron_mask].copy()
        print(f"    Found {len(hits_df_iron)} matches in iron-related rows ({hits_df_iron['WerkblattID'].nunique()} reports)")
    else:
        hits_df_iron = hits_df.copy()
    
    # Step 6: Aggregate by year and group (on filtered data)
    print("\n[6] Aggregating counts by year and group...")
    aggregated_df = aggregate_by_year_group(hits_df_iron, keyword_groups)
    
    aggregated_output_path = f"{output_dir}/keyword_counts_by_year.csv"
    aggregated_df.to_csv(aggregated_output_path, index=False)
    print(f"    Saved aggregated counts to: {aggregated_output_path}")
    
    # Step 7: Create plot
    print("\n[7] Creating visualization...")
    plot_output_path = f"{output_dir}/keyword_timeline.png"
    create_plot(aggregated_df, plot_output_path, keyword_groups=keyword_groups)
    
    # Step 8: Create group subplots
    print("\n[8] Creating group subplots...")
    subplots_output_path = f"{output_dir}/keyword_timeline_by_group.png"
    create_group_subplots(aggregated_df, subplots_output_path, keyword_groups=keyword_groups)
    
    # Step 9: Create stacked area plot
    print("\n[9] Creating stacked area plot...")
    stacked_output_path = f"{output_dir}/keyword_timeline_stacked.png"
    create_stacked_area_plot(aggregated_df, stacked_output_path, keyword_groups=keyword_groups)
    
    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    if not aggregated_df.empty:
        print(f"Year range: {aggregated_df['year'].min()} - {aggregated_df['year'].max()}")
        print(f"Total unique years: {aggregated_df['year'].nunique()}")
        print(f"Keyword groups analyzed: {aggregated_df['group'].nunique()}")
        print(f"Total report-year-group combinations: {len(aggregated_df)}")
    else:
        print("No keyword matches found.")
    
    print("\nOutput files:")
    print(f"  - {hits_output_path}")
    print(f"  - {earliest_output_path}")
    print(f"  - {aggregated_output_path}")
    print(f"  - {plot_output_path}")
    print(f"  - {subplots_output_path}")
    print(f"  - {stacked_output_path}")
    
    print("\n" + "="*60)
    print("DONE!")
    print("="*60)

if __name__ == "__main__":
    main()