import streamlit as st
import pandas as pd
from collections import Counter
import chardet
import os
import sys

# Try importing NLTK with error handling
try:
    import nltk
    from nltk import FreqDist, Text as nltk_text, ngrams
    from nltk.tokenize import RegexpTokenizer, sent_tokenize
    NLTK_AVAILABLE = True
except ImportError as e:
    st.error(f"NLTK import failed: {e}")
    st.error("Please ensure NLTK is installed properly.")
    NLTK_AVAILABLE = False

# Try importing other libraries
try:
    from wordcloud import WordCloud
    import matplotlib.pyplot as plt
    WORDCLOUD_AVAILABLE = True
except ImportError as e:
    st.warning(f"Amafumagama ayala ukuvuleka: {e}")
    WORDCLOUD_AVAILABLE = False

# Try importing keyness with fallback
try:
    from keyness import log_likelihood
    KEYNESS_AVAILABLE = True
except ImportError as e:
    st.warning(f"Keyness library not available:: {e}. Keyness analysis will be disabled.")
    KEYNESS_AVAILABLE = False

# Download required NLTK data with better error handling
@st.cache_data
def ensure_punkt_download():
    if not NLTK_AVAILABLE:
        return False
    
    try:
        # Try to find punkt tokenizer
        nltk.data.find('tokenizers/punkt')
        return True
    except LookupError:
        try:
            # Download punkt tokenizer
            nltk.download('punkt', quiet=True)
            # Verify download
            nltk.data.find('tokenizers/punkt')
            return True
        except Exception as e:
            st.error(f"Failed to download NLTK punkt tokenizer: {e}")
            return False

# Initialize the app only if NLTK is available
if NLTK_AVAILABLE:
    punkt_available = ensure_punkt_download()
    if not punkt_available:
        st.error("NLTK punkt tokenizer is required but couldn't be downloaded.")
        st.stop()
    
    # Initialize tokenizer
    tokenizer = RegexpTokenizer(r'\w+')
else:
    st.error("NLTK is required for this application to work properly.")
    st.stop()

# Streamlit app
st.title("🔬 Uhlelo Lokuhlaziya Imibhalo")
st.markdown("### Uhlelo LwesiZulu Lokuhlaziya Imibhalo")

# Author information in sidebar
with st.sidebar:
    st.markdown("### 👥 Umlobi wohlelo")
    st.info("""
    **Lolu hlelo lusungulwe ngu:**
    
    🎓 **Mthuli Buthelezi**  
    
    
    🎓 **Ubuchwepheshe boLuntu**  
            
            
       **mthulibuthelezi08@gmail.com**     
    
    """)

st.markdown("---")
st.write("📂 Faka umbhalo ukuze uwuhlaziye.")

# File upload
uploaded_file = st.file_uploader("📁 Khetha umbhalo", type="txt")

# Session state to store tokenized text
if 'tokens' not in st.session_state:
    st.session_state.tokens = None
    st.session_state.text = None
    st.session_state.filename = None

if uploaded_file:
    # Show file info
    st.success(f"✅ Isigudlo esiqukethe umbhalo sesifakiwe: {uploaded_file.name}")
    
    # Detect encoding
    with st.spinner("🔍 Ukuxilonga isigudlo..."):
        raw_data = uploaded_file.read()
        result = chardet.detect(raw_data)
        encoding = result['encoding'] or 'utf-8'
    
    try:
        # Decode with detected encoding
        st.session_state.text = raw_data.decode(encoding)
        st.session_state.tokens = tokenizer.tokenize(st.session_state.text)
        st.session_state.filename = uploaded_file.name
        
        # Show file stats
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("📝 Ukuxilonga", encoding)
        with col2:
            st.metric("📊 Isibalo samagama", len(st.session_state.tokens))
        with col3:
            st.metric("📄 Isibalo sezinhlamvu", len(st.session_state.text))
            
    except UnicodeDecodeError as e:
        st.error(f"❌ Isigudlo asizange sixilongeke kahle: {e}")
        st.error("Yenza isiqiniseko sokuba isigudlo siyakwazi ukuba sivuleke ngalolu hlelo (UTF-8, Latin-1, or ANSI).")
        st.stop()

    # Analysis type selection
    st.markdown("---")
    analysis_options = [
        "📊 Uhlumagama", 
        "🔍 Imvumelwanomagama", 
        "🔗 Onhlamvunye", 
        "📈 Isibalo samagama"
    ]
    
    # Add keyness option only if available
    if KEYNESS_AVAILABLE:
        analysis_options.insert(2, "🎯 Ubungqikithimagama")
    
    # Add wordcloud option only if available
    if WORDCLOUD_AVAILABLE:
        analysis_options.append("☁️ Amafumagama")
    
    # Always add letter frequency (doesn't need special libraries)
    analysis_options.append("🔤 Isibalo sezinhlamvu zamagama")

    analysis_type = st.selectbox("🔬 Khetha uhlobo lokuhlaziya:", analysis_options)

    tokens = st.session_state.tokens
    text = st.session_state.text

    # Analysis sections
    st.markdown("---")
    
    if analysis_type == "📊 Uhlumagama":
        st.header("📊 Ukuhlaziya uhlumagama")
        
        with st.spinner("🔄 Ukukhiqiza isibalo sohlumagama..."):
            freq_dist = FreqDist(tokens)
            freq_df = pd.DataFrame(
                sorted(freq_dist.items(), key=lambda x: x[1], reverse=True), 
                columns=["Igama", "Isibalo sokusetshenziswa kwalo"]
            )
            
            # Add percentage column
            total_words = len(tokens)
            freq_df["Amaphesenti"] = (freq_df["Isibalo"] / total_words * 100).round(2)
        
        # Display controls
        col1, col2 = st.columns(2)
        with col1:
            top_n = st.slider("Veza amagama asetshenziswe kakhulu", 10, min(500, len(freq_df)), 50)
        with col2:
            min_freq = st.slider("Isibalo esiphansi", 1, 20, 1)
        
        # Filter data
        filtered_df = freq_df[freq_df["Isibalo"] >= min_freq].head(top_n)
        
        # Display results
        st.dataframe(filtered_df, use_container_width=True)
        
        # Download button
        csv = filtered_df.to_csv(index=False)
        st.download_button(
            "📥 Guqula kube yisigudlo esiyi-CSV", 
            csv, 
            f"igama_isibalo salo_{st.session_state.filename}.i-csv",
            mime="Uhlumagama olusesigudlweni esiyi-csv"
        )

    elif analysis_type == "🔍 Imvumelwanomagama":
        st.header("🔍 Ukuhlaziya imvumelwanomagama")
        
        search_word = st.text_input("🔎 Loba igama (Loba igama okuzoxilongwa imvumelwano yalo):", placeholder="Loba igama...")
        
        if search_word:
            with st.spinner(f"🔄 Ukukhangela igama '{search_word}'..."):
                nltk_text_obj = nltk_text(tokens)
                concordance_list = nltk_text_obj.concordance_list(search_word.lower())
                
                if concordance_list:
                    st.success(f"✅ Kutholakale {len(concordance_list)} kokusetshenziswa kwegama elithi '{search_word}'")
                    
                    # Create DataFrame for better display
                    concordance_data = []
                    for i, conc in enumerate(concordance_list):
                        concordance_data.append({
                            "Umugqa #": i + 1,
                            "Indawo emishweni lapho okuvela khona igama okuxilongwa imvumelwano yalo": conc.line
                        })
                    
                    concordance_df = pd.DataFrame(concordance_data)
                    st.dataframe(concordance_df, use_container_width=True)
                    
                    # Download button
                    csv = concordance_df.to_csv(index=False)
                    st.download_button(
                        "📥 Londoloza Imvumelwanomagama", 
                        csv, 
                        f"Imvumelwanomagama_{search_word}_{st.session_state.filename}.i-csv",
                        mime="Imvumelwanomagama esesigudlweni esiyi-csv"
                    )
                else:
                    st.warning(f"⚠️ Ayikho imvumelwanomagama etholakalile yegama elithi: '{search_word}'")

    elif analysis_type == "🎯 Ubungqikithimagama" and KEYNESS_AVAILABLE:
        st.header("🎯 Ukuhlaziya ubungqikithimagama")
        st.info("📋 Faka umbhalo ocutshungulwayo ukuze uqhathaniswe naloyo oyisendlalelo.")
        
        reference_file = st.file_uploader("📁 Khetha umbhalo oyisendlalelo", type="i-txt")
        
        if reference_file:
            with st.spinner("🔄 Ukuhlelemba umbhalo oyisendlalelo..."):
                raw_ref_data = reference_file.read()
                ref_result = chardet.detect(raw_ref_data)
                ref_encoding = ref_result['encoding'] or 'utf-8'
                
                try:
                    ref_text = raw_ref_data.decode(ref_encoding)
                    st.success(f"✅ Umbhalo oyisendlalelo usufakiwe: {reference_file.name}")
                    
                    # Prepare data for keyness analysis
                    ref_tokens = [tokenizer.tokenize(t) for t in sent_tokenize(ref_text)]
                    corpus_sents = [tokenizer.tokenize(t) for t in sent_tokenize(text)]
                    
                    # Calculate keyness
                    with st.spinner("🔄 Ukukhiqiza ubungqikithimagama..."):
                        keyness_results = log_likelihood(corpus_sents, ref_tokens)
                        keyness_df = pd.DataFrame(keyness_results, columns=["Igama", "i-Log Likelihood"])
                        keyness_df["Ubumqoka"] = keyness_df["i-Log Likelihood"].apply(
                            lambda x: "Okuphezulu kakhulu" if x > 15.13 else 
                                     "Okuphezulu" if x > 10.83 else 
                                     "Okuphakathi" if x > 6.63 else "Low"
                        )
                    
                    st.dataframe(keyness_df.head(100), use_container_width=True)
                    
                    # Download button
                    csv = keyness_df.to_csv(index=False)
                    st.download_button(
                        "📥 Londoloza isibalo semiphumela yobungqikithimagama", 
                        csv, 
                        f"Ubungqikithimagama_{st.session_state.filename}.i-csv",
                        mime="Ubungqikithimagama obusesigudlweni esiyi-csv"
                    )
                    
                except UnicodeDecodeError as e:
                    st.error(f"❌ Umbhalo oyisendlalelo awuzange ufundeke: {e}")

    elif analysis_type == "🔗 Onhlamvunye":
        st.header("🔗 Ukuhlaziya onhlamvunye")
        
        col1, col2 = st.columns(2)
        with col1:
            n = st.slider("📏 Khetha inani lonhlamvunye", 1, 5, 2)
        with col2:
            top_n = st.slider("📊 Khetha ukuba ufuna ukuveza onhlamvunye abangakanani", 10, 200, 50)
        
        with st.spinner(f"🔄 Ukukhiqiza isibalo {n}-sonhlamvunye..."):
            if n == 1:
                # For unigrams, use the existing tokens
                n_gram_freq = FreqDist(tokens)
            else:
                n_grams = list(ngrams(tokens, n))
                n_gram_freq = FreqDist([" ".join(gram) for gram in n_grams])
            
            n_gram_df = pd.DataFrame(
                sorted(n_gram_freq.items(), key=lambda x: x[1], reverse=True)[:top_n], 
                columns=[f"{n}-wonhlamvunye", "Isibalo sokusetshenziswa kwabo"]
            )
        
        st.dataframe(n_gram_df, use_container_width=True)
        
        # Download button
        csv = n_gram_df.to_csv(index=False)
        st.download_button(
            "📥 Londoloza onhlamvunye", 
            csv, 
            f"{n}grams_{st.session_state.filename}.csv",
            mime="Onhlamvunye abasesigudlweni esiyi-csv"
        )

    elif analysis_type == "☁️ Amafumagama" and WORDCLOUD_AVAILABLE:
        st.header("☁️ Ukukhiqiza isithombe samafumagama")
        
        col1, col2 = st.columns(2)
        with col1:
            max_words = st.slider("Isibalo samagama avele lapha esithombeni", 50, 200, 100)
        with col2:
            min_freq = st.slider("Ubungako bamagama asetshenziswe embhalweni", 1, 10, 2)
        
        with st.spinner("🎨 Ukukhiqizwa kwamafumagama..."):
            # Filter tokens by frequency
            freq_dist = FreqDist(tokens)
            filtered_words = {word: freq for word, freq in freq_dist.items() if freq >= min_freq}
            
            if filtered_words:
                wordcloud = WordCloud(
                    width=800, 
                    height=400, 
                    background_color="white",
                    max_words=max_words,
                    colormap='autumn'
                ).generate_from_frequencies(filtered_words)
                
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.imshow(wordcloud, interpolation="bilinear")
                ax.axis("off")
                st.pyplot(fig)
                
                # Save and download option
                plt.savefig("amafumagama.png", bbox_inches='tight', dpi=300)
                with open("amafumagama.png", "rb") as file:
                    st.download_button(
                        "📥 Londoloza amafumagama", 
                        file, 
                        f"amafumagama_{st.session_state.filename}.png",
                        mime="isithombe/png"
                    )
            else:
                st.warning("⚠️ Isibalo samagama asenele ukuba kukhiqizwe isibalo samagama.")

    elif analysis_type == "🔤 Isibalo sezinhlamvu zamagama":
        st.header("🔤 Ukuhlaziya isibalo sezinhlamvu zamagama")
        
        with st.spinner("🔄 Ukuhlaziya isibalo sezinhlamvu zamagama..."):
            # Get only alphabetic characters
            letters = [char.lower() for char in text if char.isalpha()]
            letter_freq = Counter(letters)
            
            total_letters = sum(letter_freq.values())
            letter_data = []
            
            for letter, freq in sorted(letter_freq.items(), key=lambda x: x[1], reverse=True):
                letter_data.append({
                    "Uhlamvu": letter.upper(),
                    "Isibalo sokusetshenziswa kohlamvu": freq,
                    "Amaphesenti": round((freq / total_letters * 100), 2)
                })
            
            letter_df = pd.DataFrame(letter_data)
        
        # Display results
        st.dataframe(letter_df, use_container_width=True)
        
        # Summary statistics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("🔤 Isibalo sezinhlamvu zonke", total_letters)
        with col2:
            st.metric("🎯 Izinhlamvu ezingajwayelekile", len(letter_freq))
        with col3:
            most_common = letter_df.iloc[0]
            st.metric("📊 Uhlamvu olusetshenziswe kakhulu", f"{most_common['Uhlamvu']} ({most_common['Iphesenti']}%)")
        
        # Download button
        csv = letter_df.to_csv(index=False)
        st.download_button(
            "📥 Londoloza isibalo sokusetshenziswa kwezinhlamvu", 
            csv, 
            f"uhlamvu_ukusabalala kwalo_{st.session_state.filename}.i-csv",
            mime="isibalo sezinhlamvu zamagama esisesigudlweni esiyi-csv"
        )

    elif analysis_type == "📈 Isibalo samagama":
        st.header("📈 Ukukhiqiza isibalo samagama")
        
        # Calculate comprehensive statistics
        total_words = len(tokens)
        unique_words = len(set(tokens))
        total_chars = len(text)
        sentences = sent_tokenize(text)
        total_sentences = len(sentences)
        
        # Display main statistics
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("📝 Isibalo esiphelele samagama onke", f"{total_words:,}")
            st.metric("🔤 Isibalo esiphelele sezinhlamvu zamagama", f"{total_chars:,}")
            st.metric("📄 Isibalo esiphelele semisho yonke", f"{total_sentences:,}")
        
        with col2:
            st.metric("🎯 Amagama angajwayelekile", f"{unique_words:,}")
            st.metric("📊 Ukwehlukahlukana kwamagama", f"{(unique_words/total_words):.3f}")
            if total_sentences > 0:
                st.metric("📏 Isilinganiso samagama/Isilinganiso semisho", f"{(total_words/total_sentences):.1f}")
        
        # Additional statistics
        st.subheader("📋 Izincukatha ezipheleleyo")
        
        word_lengths = [len(word) for word in tokens]
        avg_word_length = sum(word_lengths) / len(word_lengths) if word_lengths else 0
        
        stats_data = {
            "Izincukathamanani": [
                "Isilinganiso sobude begama ngalinye",
                "Ubude begama obufishane kakhulu", 
                "Ubude begama obubude kakhulu",
                "Izinhlamvu zamagama",
                "Ukunotha kolimi (%)"
            ],
            "Value": [
                f"{avg_word_length:.2f} characters",
                f"{min(word_lengths)} characters" if word_lengths else "N/A",
                f"{max(word_lengths)} characters" if word_lengths else "N/A", 
                f"{len([c for c in text if not c.isspace()]):,}",
                f"{(unique_words/total_words)*100:.2f}%"
            ]
        }
        
        stats_df = pd.DataFrame(stats_data)
        st.dataframe(stats_df, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p><strong>🔬 Uhlelo LwesiZulu Lokuhlaziya Imibhalo</strong></p>
    <p><em>Uhlelo Lwesizindalwazi Lokucwaninga kanye Nokufunda Ulimi LwesiZulu</em></p>
</div>
""", unsafe_allow_html=True)