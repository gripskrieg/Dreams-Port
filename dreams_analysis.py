import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.tag import pos_tag
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from collections import Counter
import re
import os
import ssl
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

# Download necessary NLTK data
try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('tokenizers/punkt_tab')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
    nltk.data.find('taggers/averaged_perceptron_tagger')
    nltk.data.find('taggers/averaged_perceptron_tagger_eng')
except LookupError:
    print("Downloading necessary NLTK data...")
    nltk.download('punkt')
    nltk.download('punkt_tab')
    nltk.download('stopwords')
    nltk.download('wordnet')
    nltk.download('averaged_perceptron_tagger')
    nltk.download('averaged_perceptron_tagger_eng')
    print("Download complete.")

def get_wordnet_pos(treebank_tag):
    """Converts treebank tag to wordnet tag for better lemmatization."""
    if treebank_tag.startswith('J'):
        return nltk.corpus.wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return nltk.corpus.wordnet.VERB
    elif treebank_tag.startswith('N'):
        return nltk.corpus.wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return nltk.corpus.wordnet.ADV
    else:
        return nltk.corpus.wordnet.NOUN

def preprocess_text(text):
    """
    Preprocesses the text data similar to the MATLAB script.
    """
    tokens = word_tokenize(text)
    custom_stop_words = set(["Vogon", "vogon"]) 
    pos_tags = pos_tag(tokens)
    lemmatizer = WordNetLemmatizer()
    lemmatized_tokens = []
    for word, tag in pos_tags:
        wntag = get_wordnet_pos(tag)
        lemmatized_tokens.append(lemmatizer.lemmatize(word, pos=wntag))
        
    clean_tokens = []
    stop_words = set(stopwords.words('english'))
    
    for token in lemmatized_tokens:
        if not token.isalpha():
            continue
        token_lower = token.lower()
        if token_lower in stop_words or token_lower in custom_stop_words:
            continue
        if len(token_lower) <= 2 or len(token_lower) >= 15:
            continue
        clean_tokens.append(token_lower)
        
    return clean_tokens

class DreamApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Dream Analysis Tool")
        self.root.geometry("1000x800")

        # Style
        style = ttk.Style()
        style.theme_use('clam')

        # Frame for controls
        control_frame = ttk.Frame(root, padding="10")
        control_frame.pack(fill=tk.X)

        self.load_btn = ttk.Button(control_frame, text="Load Dream File", command=self.load_file)
        self.load_btn.pack(side=tk.LEFT, padx=5)

        self.status_label = ttk.Label(control_frame, text="No file loaded.")
        self.status_label.pack(side=tk.LEFT, padx=5)

        # Notebook for tabs
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Tabs
        self.tab_wordcloud = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_wordcloud, text="Word Cloud")

        self.tab_freq = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_freq, text="Word Frequency")

        self.tab_stats = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_stats, text="Statistics & Sentiment")

        self.text_stats = tk.Text(self.tab_stats, wrap=tk.WORD, font=("Courier", 12))
        self.text_stats.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

    def load_file(self):
        file_path = filedialog.askopenfilename(filetypes=[("Text Files", "*.txt"), ("All Files", "*.*")])
        if not file_path:
            return

        self.status_label.config(text=f"Processing: {os.path.basename(file_path)}...")
        self.root.update()

        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text_data = f.read()
            
            self.process_data(text_data)
            self.status_label.config(text=f"Loaded: {os.path.basename(file_path)}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to process file: {e}")
            self.status_label.config(text="Error loading file.")

    def process_data(self, text_data):
        processed_tokens = preprocess_text(text_data)
        
        if not processed_tokens:
            messagebox.showwarning("Warning", "No valid words found in the text.")
            return

        # 1. Word Cloud
        self.show_wordcloud(processed_tokens)

        # 2. Frequency
        self.show_frequency(processed_tokens)

        # 3. Stats & Sentiment
        self.show_stats(text_data, processed_tokens)

    def show_wordcloud(self, tokens):
        # Clear previous
        for widget in self.tab_wordcloud.winfo_children():
            widget.destroy()

        text_for_cloud = " ".join(tokens)
        wordcloud = WordCloud(width=800, height=600, background_color='white').generate(text_for_cloud)
        
        fig = plt.Figure(figsize=(8, 6), dpi=100)
        ax = fig.add_subplot(111)
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        ax.set_title("Dream Word Cloud")

        canvas = FigureCanvasTkAgg(fig, master=self.tab_wordcloud)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def show_frequency(self, tokens):
        # Clear previous
        for widget in self.tab_freq.winfo_children():
            widget.destroy()

        word_counts = Counter(tokens)
        top_20 = word_counts.most_common(20)
        words, counts = zip(*top_20)

        fig = plt.Figure(figsize=(10, 6), dpi=100)
        ax = fig.add_subplot(111)
        ax.bar(words, counts)
        ax.set_title("Top 20 Words Frequency")
        ax.tick_params(axis='x', rotation=45)
        fig.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=self.tab_freq)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def show_stats(self, original_text, tokens):
        self.text_stats.delete(1.0, tk.END)
        
        # Word Counts
        word_counts = Counter(tokens)
        top_20 = word_counts.most_common(20)
        
        stats_text = "--- Top 20 Words ---\n"
        for word, count in top_20:
            stats_text += f"{word}: {count}\n"
        
        # Sentiment
        analyzer = SentimentIntensityAnalyzer()
        vs = analyzer.polarity_scores(original_text)
        
        stats_text += "\n--- Sentiment Analysis ---\n"
        stats_text += f"Overall Sentiment Scores:\n"
        stats_text += f"  Positive: {vs['pos']}\n"
        stats_text += f"  Neutral:  {vs['neu']}\n"
        stats_text += f"  Negative: {vs['neg']}\n"
        stats_text += f"  Compound: {vs['compound']} "
        
        if vs['compound'] >= 0.05:
            stats_text += "(Positive)\n"
        elif vs['compound'] <= -0.05:
            stats_text += "(Negative)\n"
        else:
            stats_text += "(Neutral)\n"

        self.text_stats.insert(tk.END, stats_text)

def main():
    root = tk.Tk()
    app = DreamApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
