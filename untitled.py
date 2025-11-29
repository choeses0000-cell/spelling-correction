import streamlit as st
import os
from pathlib import Path
from spellchecker import SpellChecker
import nltk
from nltk.tokenize import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer
import csv
from datetime import datetime
import pandas as pd
import tempfile
import zipfile
import shutil
from io import StringIO # 텍스트 입력을 파일처럼 처리하기 위해 추가

# ----------------------------
# NLTK setup (기존 코드와 동일)
# ----------------------------
@st.cache_resource
def ensure_nltk():
    """NLTK punkt 토크나이저를 다운로드하고 캐시합니다."""
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
    return True

# ----------------------------
# Helper Functions (기존 코드와 동일)
# ----------------------------
def tokenize_text(text: str):
    return word_tokenize(text)

def is_candidate_word(tok: str) -> bool:
    if not isinstance(tok, str):
        return False
    if not tok.isalpha():
        return False
    if len(tok) <= 2:
        return False
    if tok.isupper():
        return False
    return True

def count_real_words(text: str) -> int:
    return sum(1 for t in tokenize_text(text) if is_candidate_word(t))

@st.cache_resource
def get_spell_checker():
    return SpellChecker(language='en')

# analyze_spelling 함수 (기존 코드와 동일)
def analyze_spelling(text: str, spell_checker: SpellChecker):
    tokens = tokenize_text(text)
    candidate_indices = [i for i, t in enumerate(tokens) if is_candidate_word(t)]
    candidate_words = [tokens[i].lower() for i in candidate_indices]
    
    if not candidate_words:
        return {}, 0

    misspelled = spell_checker.unknown(candidate_words)

    corrections = {}
    error_count = 0
    
    for idx, lw in zip(candidate_indices, candidate_words):
        if lw in misspelled:
            surface = tokens[idx]
            suggestion = spell_checker.correction(lw) or surface
            corrections.setdefault(surface, suggestion)
            error_count += 1

    return corrections, error_count

# correct_spelling 함수 (기존 코드와 동일)
def correct_spelling(text: str, spell_checker: SpellChecker):
    detok = TreebankWordDetokenizer()
    tokens = tokenize_text(text)

    candidate_indices = [i for i, t in enumerate(tokens) if is_candidate_word(t)]
    candidate_words = [tokens[i].lower() for i in candidate_indices]
    misspelled = spell_checker.unknown(candidate_words)

    for i, lw in zip(candidate_indices, candidate_words):
        if lw in misspelled:
            orig = tokens[i]
            suggestion = spell_checker.correction(lw)
            
            if isinstance(suggestion, str) and suggestion:
                if orig.istitle():
                    suggestion = suggestion.capitalize()
                elif orig.isupper():
                    suggestion = suggestion.upper()
                
                tokens[i] = suggestion

    tokens = [t if isinstance(t, str) else "" for t in tokens]
    return detok.detokenize(tokens)


def generate_highlight_html(text: str, corrections: dict):
    html_parts = []
    tokens = tokenize_text(text)
    
    for tok in tokens:
        if tok in corrections:
            suggestion = corrections[tok]
            html_parts.append(
                f'<span style="background-color:yellow; padding: 2px; border-radius: 3px; cursor: pointer;" title="Correction: {suggestion}">{tok} ({suggestion})</span>'
            )
        else:
            html_parts.append(tok)
            
    return ' '.join(html_parts)

# create_csv_data 함수 (기존 코드와 동일)
def create_csv_data(error_summary: dict):
    summary_data = []
    detail_data = []
    
    for filename, data in error_summary.items():
        total_words = count_real_words(data['original_text'])
        error_rate = (data['error_count'] / total_words * 100) if total_words > 0 else 0
        summary_data.append({
            'Filename': filename,
            'Total Word Count': total_words,
            'Error Count': data['error_count'],
            'Error Rate (%)': f"{error_rate:.2f}"
        })
        
        for word in sorted(data['errors'].keys(), key=str.lower):
            detail_data.append({
                'Filename': filename,
                'Misspelled Word (surface)': word,
                'Correction': data['errors'][word]
            })
            
    summary_df = pd.DataFrame(summary_data)
    detail_df = pd.DataFrame(detail_data)

    return summary_df, detail_df

# process_uploaded_files 함수 (기존 코드와 동일)
def process_uploaded_files(uploaded_files, output_dir_path, progress_bar, status_text):
    """업로드된 파일 목록을 처리하고 결과를 output_dir_path에 저장합니다."""
    spell = get_spell_checker()
    error_summary = {}
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    total_files = len(uploaded_files)
    status_text.text(f"Found {total_files} text files. Starting processing...")
    
    for idx, uploaded_file in enumerate(uploaded_files, start=1):
        filename = uploaded_file.name
        
        try:
            content = uploaded_file.getvalue().decode("utf-8")
        except UnicodeDecodeError:
            content = uploaded_file.getvalue().decode("utf-8", errors='replace')

        status_text.text(f"Processing ({idx}/{total_files}): {filename}")
        progress_bar.progress(idx / total_files)

        errors, error_count = analyze_spelling(content, spell)
        error_summary[filename] = {
            'error_count': error_count,
            'errors': errors,
            'original_text': content
        }

        # 1. Save corrected txt
        corrected_text = correct_spelling(content, spell)
        corrected_path = output_dir_path / filename
        corrected_path.write_text(corrected_text, encoding='utf-8')

        # 2. Save highlighted html
        html_content = generate_highlight_html(content, errors)
        html_path = output_dir_path / f"{Path(filename).stem}_highlighted.html"
        html_path.write_text(html_content, encoding='utf-8')

    # 3. Create and save CSV summary/detail
    summary_df, detail_df = create_csv_data(error_summary)
    
    summary_csv_path = output_dir_path / f"spelling_error_summary_{timestamp}.csv"
    detail_csv_path = output_dir_path / f"spelling_error_details_{timestamp}.csv"
    
    summary_df.to_csv(summary_csv_path, index=False, encoding='utf-8')
    detail_df.to_csv(detail_csv_path, index=False, encoding='utf-8')
    
    progress_bar.progress(1.0)
    
    return output_dir_path, summary_df, detail_df

# ----------------------------
# Streamlit GUI
# ----------------------------
def handle_results(result_dir, summary_df, detail_df, is_single_text=False):
    """처리 결과를 표시하고 다운로드 버튼을 생성하는 공통 함수"""
    st.markdown("---")
    st.header("✨ 처리 결과")

    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 오류 요약 (Summary)")
        st.dataframe(summary_df)
    
    with col2:
        st.subheader("🔍 오류 상세 (Detail)")
        st.dataframe(detail_df)
    
    if not is_single_text:
        # ZIP 다운로드 (파일 처리 모드에서만)
        with tempfile.TemporaryDirectory() as temp_dir:
            zip_filename = f"spelling_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.zip"
            zip_path = Path(temp_dir) / zip_filename
            
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                for file_in_dir in result_dir.iterdir():
                    # ZIP 파일에 파일을 추가할 때, 경로 이슈를 피하기 위해 파일 이름만 사용
                    zipf.write(file_in_dir, file_in_dir.name)

            with open(zip_path, "rb") as f:
                st.download_button(
                    label="⬇️ 모든 결과 파일 ZIP 다운로드",
                    data=f.read(),
                    file_name=zip_filename,
                    mime="application/zip",
                    key="download_zip"
                )
                st.success("다운로드 버튼을 클릭하여 모든 결과물(TXT, HTML, CSV)을 받으세요.")

# ----------------------------
# 텍스트 입력 처리 함수
# ----------------------------
def process_single_text(text_content):
    """단일 텍스트 내용을 처리하고 결과를 표시합니다."""
    spell = get_spell_checker()
    
    if not text_content:
        st.warning("입력된 텍스트가 없습니다. 텍스트를 입력해 주세요.")
        return

    # 텍스트 분석
    errors, error_count = analyze_spelling(text_content, spell)
    
    # 텍스트 교정
    corrected_text = correct_spelling(text_content, spell)
    
    # 하이라이트 HTML 생성
    html_content = generate_highlight_html(text_content, errors)

    # 결과를 DataFrame 형태로 변환 (Filename을 'Input_Text'로 가정)
    error_summary = {
        'Input_Text': {
            'error_count': error_count,
            'errors': errors,
            'original_text': text_content
        }
    }
    summary_df, detail_df = create_csv_data(error_summary)
    
    # 결과 표시
    st.subheader("교정 결과")
    st.code(corrected_text, language='text')

    st.subheader("하이라이트 미리보기 (오류 단어 (교정 단어))")
    st.markdown(html_content, unsafe_allow_html=True)
    
    # DataFrame 결과 표시
    handle_results(None, summary_df, detail_df, is_single_text=True)
    
    # 교정된 텍스트 다운로드 버튼
    st.download_button(
        label="⬇️ 교정된 텍스트 다운로드",
        data=corrected_text.encode('utf-8'),
        file_name="corrected_text.txt",
        mime="text/plain"
    )

def main():
    st.set_page_config(page_title="맞춤법 교정 및 보고서 생성 툴", layout="wide")
    st.title("📚 파일/텍스트 일괄 맞춤법 교정 툴")
    
    # NLTK 초기화
    ensure_nltk()

    st.sidebar.header("사용법")
    st.sidebar.markdown(
        """
        **1. 파일 업로드:** 여러 .txt 파일을 업로드하여 일괄 처리합니다.
        **2. 텍스트 입력:** 텍스트를 직접 입력/붙여넣어 검사합니다.
        
        **결과:** 교정된 텍스트/파일, 오류 하이라이트, 오류 요약/상세 보고서를 얻을 수 있습니다.
        """
    )
    st.markdown("---")

    # 탭 인터페이스로 기능 분리
    tab_file, tab_text = st.tabs(["📂 파일 업로드 및 일괄 처리", "✍️ 텍스트 직접 입력"])

    with tab_file:
        st.header("1. 검사할 TXT 파일 업로드")
        uploaded_files = st.file_uploader(
            "확장자가 .txt인 파일을 여러 개 선택해 주세요.",
            type=['txt'],
            accept_multiple_files=True
        )

        if uploaded_files:
            st.info(f"총 {len(uploaded_files)}개의 파일이 업로드되었습니다.")

            if st.button("🚀 맞춤법 검사 및 보고서 생성 (파일)", key="start_process_file", type="primary"):
                with tempfile.TemporaryDirectory() as temp_dir:
                    output_dir_path = Path(temp_dir) / "spelling_results"
                    output_dir_path.mkdir(exist_ok=True)
                    
                    status_text = st.empty()
                    progress_bar = st.progress(0)
                    
                    try:
                        result_dir, summary_df, detail_df = process_uploaded_files(
                            uploaded_files, 
                            output_dir_path, 
                            progress_bar, 
                            status_text
                        )

                        status_text.success("✅ 파일 처리 및 보고서 생성이 완료되었습니다!")
                        handle_results(result_dir, summary_df, detail_df, is_single_text=False)

                    except Exception as e:
                        status_text.error(f"처리 중 오류 발생: {e}")
                        st.exception(e)
        
    with tab_text:
        st.header("1. 텍스트 입력")
        
        text_input = st.text_area(
            "여기에 맞춤법 검사를 원하는 텍스트를 입력하거나 붙여넣으세요.",
            height=300,
            key="text_to_analyze"
        )
        
        if st.button("🔍 맞춤법 검사 및 교정 (텍스트)", key="start_process_text", type="primary"):
            process_single_text(text_input)


if __name__ == "__main__":
    main()