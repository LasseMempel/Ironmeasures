import pandas as pd
import os
import re
from wordcloud import WordCloud
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for saving files
import matplotlib.pyplot as plt

csvPath = "/home/mempellaenger/repos/Ironmeasures/Metallwerkstatt.csv"
baseOutputDir = "/home/mempellaenger/repos/Ironmeasures"

# Common German abbreviations that end with '.' but don't mark sentence boundaries
GERMAN_ABBREVIATIONS = {
    'nr', 'z.b', 'd.h', 'bzw', 'etc', 'ca', 'evtl', 'ggf', 'inkl', 'max', 'min',
    'mr', 'mio', 'dr', 'prof', 'str', 'abs', 'art', 'bd', 'bsp', 'f', 'ff',
    'u.a', 'i.d.r', 'm.e', 'o.g', 's.o', 'u.u', 'v.a', 'geb', 'vs', 'mg', 'ggb',
    'u.s.w', 'd.h.', 'z.b.', 'bzw.', 'etc.', 'ca.', 'evtl.', 'ggf.', 'inkl.',
    'max.', 'min.', 'dr.', 'prof.', 'str.', 'abs.', 'art.', 'bd.', 'bsp.',
    'u.a.', 'i.d.r.', 'm.e.', 'o.g.', 's.o.', 'u.u.', 'v.a.', 'geb.', 'vs.',
    'mg.', 'ggb.', 'u.s.w.', 'nr.', 'jr.', 'sr.', 'jr', 'sr'
}

def load_stopwords(stopwords_dir):
    """Load stopwords from all .txt files in the given directory."""
    stopwords = set()
    for filename in os.listdir(stopwords_dir):
        if filename.endswith('.txt'):
            filepath = os.path.join(stopwords_dir, filename)
            with open(filepath, 'r', encoding='utf-8') as f:
                for line in f:
                    word = line.strip().lower()
                    if word:
                        stopwords.add(word)
    return stopwords

# Load combined stopwords
stopwords_path = "/home/mempellaenger/repos/Ironmeasures/stopwords"
stopwords = load_stopwords(stopwords_path)

objectColumn = "Gegenstand"
measureColumn = "Freitext"
period = "Datierung"
location = "Fundort"

def tokenizeText(text):
    # Tokenize the text into words
    tokens = text.split()
    return tokens

def sanitizeText(text, numbers=True, minlength=0):
    # Replace punctuation by spaces, remove special characters, and convert to lowercase
    sanitized = ''.join(char if char.isalnum() or char.isspace() else ' ' for char in text)
    sanitized = sanitized.strip().lower()
    if not numbers:
        # Remove tokens containing numbers
        words = sanitized.split()
        sanitized = ' '.join(word for word in words if not any(char.isdigit() for char in word))
    if minlength > 0:
        # Remove tokens shorter than minlength
        words = sanitized.split()
        sanitized = ' '.join(word for word in words if len(word) >= minlength)
    return sanitized
    
def column2tokens(column, numbers=True, minlength=3):
    # Convert a column of the DataFrame into a list of tokens
    tokens_list = []
    for text in column:
        sanitized_text = sanitizeText(text, numbers=numbers, minlength=minlength)
        tokens = tokenizeText(sanitized_text)
        # Filter out stopwords and empty tokens
        filtered_tokens = [token for token in tokens if token and token not in stopwords]
        tokens_list.append(filtered_tokens)
    return tokens_list

def split_into_sentences(text):
    """Split text into sentences, handling German abbreviations."""
    # Replace abbreviations with placeholders to protect them from sentence splitting
    placeholder_map = {}
    protected_text = text
    counter = 0
    for abbr in GERMAN_ABBREVIATIONS:
        # Match abbreviation with optional period at end
        pattern = r'\b' + re.escape(abbr) + r'\.?'
        for match in re.finditer(pattern, protected_text, re.IGNORECASE):
            if match.group() not in placeholder_map:
                placeholder = f"__ABBR_{counter}__"
                placeholder_map[placeholder] = match.group()
                protected_text = protected_text.replace(match.group(), placeholder, 1)
                counter += 1
    
    # Split on sentence-ending punctuation (including comma and semicolon) followed by space
    sentences = re.split(r'(?<=[.!,;!?])\s+', protected_text)
    
    # Restore abbreviations
    result = []
    for sentence in sentences:
        for placeholder, abbr in placeholder_map.items():
            sentence = sentence.replace(placeholder, abbr)
        if sentence.strip():
            result.append(sentence.strip())
    
    return result

def column2ngrams(column, n=2, filter_numbers=False):
    """
    Generate n-grams from a column, respecting sentence boundaries.
    N-grams are only generated within sentences, not across sentence boundaries.
    N-grams containing any stopword are filtered out after generation.
    
    Args:
        column: The dataframe column to process
        n: The n-gram size (2 for bigrams, 3 for trigrams)
        filter_numbers: If True, filter out n-grams containing tokens with digits
    """
    ngrams_list = []
    for text in column:
        # Split into sentences first
        sentences = split_into_sentences(text)
        for sentence in sentences:
            # Sanitize the sentence (keep numbers, no minlength filter)
            sanitized = sanitizeText(sentence, numbers=True, minlength=0)
            tokens = tokenizeText(sanitized)
            # Filter empty tokens only (keep stopwords for now)
            filtered = [t for t in tokens if t]
            # Generate n-grams within this sentence only
            for i in range(len(filtered) - n + 1):
                ngram_tokens = filtered[i:i+n]
                # Filter out n-grams that contain any stopword
                if any(token in stopwords for token in ngram_tokens):
                    continue
                # Filter out n-grams that contain tokens with numbers (if requested)
                if filter_numbers and any(any(char.isdigit() for char in token) for token in ngram_tokens):
                    continue
                ngram = '_'.join(ngram_tokens)
                ngrams_list.append(ngram)
    return ngrams_list

def create_wordcloud(dataframe, output_path, max_words=200):
    """Create a wordcloud from a dataframe with 'token' and 'count' columns."""
    # Create a dictionary from token counts
    word_freq = dict(zip(dataframe['token'], dataframe['count']))
    
    # Generate wordcloud
    wordcloud = WordCloud(
        width=1600,
        height=1200,
        background_color='white',
        max_words=max_words,
        colormap='viridis',
        contour_width=1,
        contour_color='steelblue'
    ).generate_from_frequencies(word_freq)
    
    # Save wordcloud
    plt.figure(figsize=(20, 15))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.tight_layout(pad=0)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def process_dataframe(df, output_dir, dataset_name="dataset"):
    """Process a dataframe and save token/ngram counts to the specified output directory."""
    print(f"\n{'='*60}")
    print(f"Processing: {dataset_name} ({len(df)} rows)")
    print(f"Output directory: {output_dir}")
    print(f"{'='*60}\n")
    
    textColumns = [objectColumn, measureColumn]
    
    for col in textColumns:
        # Determine if this is the object column (filter numbers) or measure column (keep numbers)
        filter_numbers = (col == objectColumn)
        
        print(f"\n>>> Processing column: {col}")
        print(f"    filter_numbers={filter_numbers}")
        
        # Generate unigrams (tokens without numbers, minlength=3)
        print(f"    Generating tokens...")
        all_tokens = column2tokens(df[col], numbers=False, minlength=3)
        # Flatten the list of token lists
        flat_tokens = [token for token_list in all_tokens for token in token_list if token]
        # Create a dataframe with token counts
        token_counts = pd.Series(flat_tokens).value_counts().reset_index()
        token_counts.columns = ['token', 'count']
        token_counts = token_counts[['count', 'token']]  # Reorder columns to count first
        # Save to CSV
        outputPath = os.path.join(output_dir, f"{col}_tokens.csv")
        token_counts.to_csv(outputPath, index=False)
        print(f"    Saved tokens.csv ({len(token_counts)} unique tokens)")
        
        # Generate wordcloud for tokens
        print(f"    Generating wordcloud for tokens (max_words=200)...")
        try:
            create_wordcloud(token_counts, os.path.join(output_dir, f"{col}_tokens.png"), max_words=200)
            print(f"    Saved tokens.png")
        except Exception as e:
            print(f"    ERROR generating tokens.png: {e}")
        
        # Generate bigrams (n=2)
        print(f"    Generating bigrams...")
        all_bigrams = column2ngrams(df[col], n=2, filter_numbers=filter_numbers)
        bigram_counts = pd.Series(all_bigrams).value_counts().reset_index()
        bigram_counts.columns = ['token', 'count']
        bigram_counts = bigram_counts[['count', 'token']]
        outputPath = os.path.join(output_dir, f"{col}_bigrams.csv")
        bigram_counts.to_csv(outputPath, index=False)
        print(f"    Saved bigrams.csv ({len(bigram_counts)} unique bigrams)")
        
        # Generate wordcloud for bigrams
        print(f"    Generating wordcloud for bigrams (max_words=200)...")
        try:
            create_wordcloud(bigram_counts, os.path.join(output_dir, f"{col}_bigrams.png"), max_words=200)
            print(f"    Saved bigrams.png")
        except Exception as e:
            print(f"    ERROR generating bigrams.png: {e}")
        
        # Generate trigrams (n=3)
        print(f"    Generating trigrams...")
        all_trigrams = column2ngrams(df[col], n=3, filter_numbers=filter_numbers)
        trigram_counts = pd.Series(all_trigrams).value_counts().reset_index()
        trigram_counts.columns = ['token', 'count']
        trigram_counts = trigram_counts[['count', 'token']]
        outputPath = os.path.join(output_dir, f"{col}_trigrams.csv")
        trigram_counts.to_csv(outputPath, index=False)
        print(f"    Saved trigrams.csv ({len(trigram_counts)} unique trigrams)")
        
        # Generate wordcloud for trigrams
        print(f"    Generating wordcloud for trigrams (max_words=200)...")
        try:
            create_wordcloud(trigram_counts, os.path.join(output_dir, f"{col}_trigrams.png"), max_words=200)
            print(f"    Saved trigrams.png")
        except Exception as e:
            print(f"    ERROR generating trigrams.png: {e}")
        
        print(f"\n<<< Completed column: {col}\n")

# Load and prepare the dataframe
print("\n" + "="*60)
print("LOADING DATA")
print("="*60)
df = pd.read_csv(csvPath, on_bad_lines='skip', sep=',')
df = df.fillna('')  # Fill NaN values with empty strings
print(f"Loaded {len(df)} rows from {csvPath}")

# Process full dataset (all)
output_dir_all = os.path.join(baseOutputDir, "all")
os.makedirs(output_dir_all, exist_ok=True)
process_dataframe(df, output_dir_all, dataset_name="ALL (full dataset)")

# Filter for iron-containing rows (Gegenstand OR Freitext contains "eisen")
print("\n" + "="*60)
print("FILTERING FOR IRON")
print("="*60)
df_iron = df[
    (df[objectColumn].str.lower().str.contains('eisen')) | 
    (df[measureColumn].str.lower().str.contains('eisen'))
]
print(f"Found {len(df_iron)} rows containing 'eisen'")

# Process iron-filtered dataset
output_dir_iron = os.path.join(baseOutputDir, "iron")
os.makedirs(output_dir_iron, exist_ok=True)
process_dataframe(df_iron, output_dir_iron, dataset_name="IRON (eisen-filtered)")

print("\n" + "="*60)
print("DONE!")
print("="*60 + "\n")