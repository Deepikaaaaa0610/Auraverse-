import streamlit as st
import pandas as pd
import numpy as np
import json
import re
import sqlite3
from pymongo import MongoClient
from bs4 import BeautifulSoup
import chardet
from datetime import datetime
from collections import Counter
import io
import hashlib
import logging
from typing import Dict, List, Any, Tuple, Optional

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="Advanced ETL Application",
    page_icon="🔄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM STYLING
# ============================================================================

st.markdown("""
    <style>
    /* Remove default white padding */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* Main header styling */
    .main-header {
        font-size: 2.8rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Section headers */
    .section-header {
        font-size: 1.8rem;
        font-weight: 600;
        color: #2ca02c;
        margin-top: 2rem;
        margin-bottom: 1rem;
        border-bottom: 3px solid #2ca02c;
        padding-bottom: 0.5rem;
    }
    
    /* Info boxes */
    .info-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1.5rem 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    
    .info-box b {
        font-size: 1.2rem;
        display: block;
        margin-bottom: 0.5rem;
    }
    
    /* Success box */
    .success-box {
        background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        color: white;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    
    /* Warning box */
    .warning-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        color: white;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
    }
    
    /* Metric cards */
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border: none;
        padding: 1rem;
        border-radius: 10px;
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    
    div[data-testid="metric-container"] label {
        color: white !important;
    }
    
    div[data-testid="metric-container"] [data-testid="stMetricValue"] {
        color: white !important;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    
    section[data-testid="stSidebar"] * {
        color: white !important;
    }
    
    /* Button styling */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.2);
    }
    
    /* Dataframe styling */
    .dataframe {
        border-radius: 10px;
        overflow: hidden;
    }
    
    /* Expander styling */
    .streamlit-expanderHeader {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 8px;
        font-weight: 600;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

if 'processed_data' not in st.session_state:
    st.session_state.processed_data = None
if 'inferred_schema' not in st.session_state:
    st.session_state.inferred_schema = None
if 'processing_log' not in st.session_state:
    st.session_state.processing_log = []
if 'error_log' not in st.session_state:
    st.session_state.error_log = []

# ============================================================================
# DATA EXTRACTION CLASS
# ============================================================================

class DataExtractor:
    """
    Extracts structured and unstructured data from mixed-format files.
    Supports JSON, HTML, XML, key-value pairs, and raw text.
    """
    
    @staticmethod
    def detect_encoding(file_bytes: bytes) -> str:
        """
        Detects the character encoding of file content.
        
        Args:
            file_bytes: Raw file content as bytes
            
        Returns:
            Detected encoding string (e.g., 'utf-8', 'ascii')
        """
        try:
            result = chardet.detect(file_bytes)
            encoding = result.get('encoding', 'utf-8')
            confidence = result.get('confidence', 0)
            
            logger.info(f"Detected encoding: {encoding} (confidence: {confidence:.2%})")
            
            # Fallback to utf-8 if confidence is too low
            return encoding if confidence > 0.5 else 'utf-8'
        except Exception as e:
            logger.error(f"Encoding detection failed: {str(e)}")
            return 'utf-8'
    
    @staticmethod
    def extract_json_objects(text: str) -> List[Dict]:
        """
        Extracts JSON objects and arrays from mixed text content.
        Handles nested structures and multiple JSON blocks.
        
        Args:
            text: Text content potentially containing JSON
            
        Returns:
            List of extracted JSON objects
        """
        json_objects = []
        
        try:
            # First, try to parse the entire text as JSON
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return parsed
                elif isinstance(parsed, dict):
                    return [parsed]
            except json.JSONDecodeError:
                pass
            
            # Pattern for JSON objects with improved nesting support
            json_pattern = r'\{(?:[^{}]|(?:\{(?:[^{}]|(?:\{[^{}]*\}))*\}))*\}'
            matches = re.finditer(json_pattern, text, re.DOTALL)
            
            for match in matches:
                try:
                    obj = json.loads(match.group())
                    if obj and isinstance(obj, dict):
                        json_objects.append(obj)
                except (json.JSONDecodeError, ValueError) as e:
                    logger.debug(f"Skipped invalid JSON object: {str(e)}")
                    continue
            
            # Pattern for JSON arrays
            array_pattern = r'\[(?:[^\[\]]|(?:\[(?:[^\[\]]|(?:\[[^\[\]]*\]))*\]))*\]'
            matches = re.finditer(array_pattern, text, re.DOTALL)
            
            for match in matches:
                try:
                    arr = json.loads(match.group())
                    if isinstance(arr, list) and len(arr) > 0:
                        # Flatten arrays of objects
                        for item in arr:
                            if isinstance(item, dict):
                                json_objects.append(item)
                            else:
                                json_objects.append({'value': item})
                except (json.JSONDecodeError, ValueError) as e:
                    logger.debug(f"Skipped invalid JSON array: {str(e)}")
                    continue
            
            logger.info(f"Extracted {len(json_objects)} JSON objects")
            
        except Exception as e:
            logger.error(f"JSON extraction error: {str(e)}")
        
        return json_objects
    
    @staticmethod
    def extract_html_data(text: str) -> List[Dict]:
        """
        Extracts structured data from HTML content including
        tables, lists, and data attributes.
        
        Args:
            text: HTML content as string
            
        Returns:
            List of extracted data dictionaries
        """
        data = []
        
        try:
            soup = BeautifulSoup(text, 'html.parser')
            
            # Extract HTML tables with headers
            tables = soup.find_all('table')
            for table_idx, table in enumerate(tables):
                rows = table.find_all('tr')
                
                # Try to find headers
                headers = []
                header_row = table.find('thead')
                if header_row:
                    headers = [th.get_text(strip=True) for th in header_row.find_all(['th', 'td'])]
                elif rows:
                    first_row = rows[0]
                    potential_headers = first_row.find_all('th')
                    if potential_headers:
                        headers = [th.get_text(strip=True) for th in potential_headers]
                        rows = rows[1:]  # Skip header row
                
                # Extract table data
                for row_idx, row in enumerate(rows):
                    cells = row.find_all(['td', 'th'])
                    if cells:
                        if headers and len(headers) == len(cells):
                            row_data = {headers[i]: cell.get_text(strip=True) 
                                       for i, cell in enumerate(cells)}
                        else:
                            row_data = {f'col_{i}': cell.get_text(strip=True) 
                                       for i, cell in enumerate(cells)}
                        
                        row_data['_source'] = 'html_table'
                        row_data['_table_index'] = table_idx
                        row_data['_row_index'] = row_idx
                        data.append(row_data)
            
            # Extract lists (ul, ol)
            lists = soup.find_all(['ul', 'ol'])
            for list_idx, lst in enumerate(lists):
                items = lst.find_all('li', recursive=False)
                if items:
                    list_data = {
                        'list_type': lst.name,
                        'list_items': [item.get_text(strip=True) for item in items],
                        '_source': 'html_list',
                        '_list_index': list_idx
                    }
                    data.append(list_data)
            
            # Extract divs/spans with data attributes
            elements = soup.find_all(attrs={'data-value': True})
            for elem_idx, elem in enumerate(elements):
                elem_data = dict(elem.attrs)
                elem_data['_text_content'] = elem.get_text(strip=True)
                elem_data['_source'] = 'html_data_attr'
                elem_data['_element_index'] = elem_idx
                data.append(elem_data)
            
            logger.info(f"Extracted {len(data)} HTML data elements")
            
        except Exception as e:
            logger.error(f"HTML extraction error: {str(e)}")
        
        return data
    
    @staticmethod
    def extract_key_value_pairs(text: str) -> List[Dict]:
        """
        Extracts key-value pairs from text using multiple patterns.
        Supports formats: key: value, key=value, key -> value
        
        Args:
            text: Text content with key-value pairs
            
        Returns:
            List of dictionaries with extracted pairs
        """
        pairs = []
        
        try:
            # Multiple patterns for different key-value formats
            patterns = [
                (r'([a-zA-Z_][a-zA-Z0-9_\s]*?)\s*:\s*([^\n\r;,}{]+)', 'colon'),
                (r'([a-zA-Z_][a-zA-Z0-9_\s]*?)\s*=\s*([^\n\r;,}{]+)', 'equals'),
                (r'([a-zA-Z_][a-zA-Z0-9_\s]*?)\s*->\s*([^\n\r;,}{]+)', 'arrow'),
            ]
            
            extracted_pairs = {}
            
            for pattern, pattern_type in patterns:
                matches = re.finditer(pattern, text)
                for match in matches:
                    key, value = match.groups()
                    key = key.strip()
                    value = value.strip()
                    
                    # Skip if key or value is too long (likely not a real pair)
                    if len(key) > 50 or len(value) > 200:
                        continue
                    
                    # Store with pattern type for deduplication
                    if key not in extracted_pairs:
                        extracted_pairs[key] = {
                            'value': value,
                            'pattern': pattern_type,
                            '_source': 'key_value_pair'
                        }
            
            # Convert to list of dictionaries
            for key, info in extracted_pairs.items():
                pair_dict = {key: info['value'], '_extraction_pattern': info['pattern'], '_source': info['_source']}
                pairs.append(pair_dict)
            
            logger.info(f"Extracted {len(pairs)} key-value pairs")
            
        except Exception as e:
            logger.error(f"Key-value extraction error: {str(e)}")
        
        return pairs
    
    def extract_all(self, file_bytes: bytes) -> List[Dict]:
        """
        Main extraction method that applies all extraction strategies
        and combines results intelligently.
        
        Args:
            file_bytes: Raw file content as bytes
            
        Returns:
            List of extracted data dictionaries
        """
        all_data = []
        
        try:
            # Detect encoding and decode
            encoding = self.detect_encoding(file_bytes)
            text = file_bytes.decode(encoding, errors='ignore')
            
            if not text.strip():
                logger.warning("Empty file content after decoding")
                return []
            
            # Extract JSON (highest priority)
            json_data = self.extract_json_objects(text)
            if json_data:
                all_data.extend(json_data)
                logger.info(f"Added {len(json_data)} JSON objects")
            
            # Extract HTML
            html_data = self.extract_html_data(text)
            if html_data:
                all_data.extend(html_data)
                logger.info(f"Added {len(html_data)} HTML elements")
            
            # Extract key-value pairs (only if no JSON/HTML found)
            if not all_data:
                kv_pairs = self.extract_key_value_pairs(text)
                if kv_pairs:
                    all_data.extend(kv_pairs)
                    logger.info(f"Added {len(kv_pairs)} key-value pairs")
            
            # If nothing extracted, chunk the text
            if not all_data:
                logger.info("No structured data found, chunking raw text")
                lines = [line.strip() for line in text.split('\n') if line.strip()]
                
                # Create meaningful chunks
                chunk_size = 10
                for i in range(0, len(lines), chunk_size):
                    chunk_lines = lines[i:i+chunk_size]
                    if chunk_lines:
                        all_data.append({
                            'text_chunk': '\n'.join(chunk_lines),
                            'chunk_index': i // chunk_size,
                            'line_count': len(chunk_lines),
                            '_source': 'raw_text'
                        })
            
            logger.info(f"Total extracted items: {len(all_data)}")
            
        except Exception as e:
            logger.error(f"Extraction failed: {str(e)}")
            st.session_state.error_log.append(f"Extraction Error: {str(e)}")
        
        return all_data

# ============================================================================
# DATA CLEANING CLASS
# ============================================================================

class DataCleaner:
    """
    Comprehensive data cleaning and transformation pipeline.
    Handles normalization, deduplication, missing values, and type inference.
    """
    
    @staticmethod
    def normalize_keys(data_list: List[Any]) -> List[Dict]:
        """
        Normalizes dictionary keys and converts non-dict items to dicts.
        Ensures consistent key naming (lowercase, underscore-separated).
        
        Args:
            data_list: List of mixed data types
            
        Returns:
            List of normalized dictionaries
        """
        normalized = []
        
        try:
            for item in data_list:
                if isinstance(item, dict):
                    new_item = {}
                    for k, v in item.items():
                        # Clean and normalize key names
                        clean_key = str(k).strip().lower()
                        clean_key = re.sub(r'[^\w\s]', '_', clean_key)
                        clean_key = re.sub(r'\s+', '_', clean_key)
                        clean_key = re.sub(r'_+', '_', clean_key).strip('_')
                        
                        # Ensure key is not empty
                        if not clean_key:
                            clean_key = f'field_{len(new_item)}'
                        
                        new_item[clean_key] = v
                    normalized.append(new_item)
                    
                elif isinstance(item, (list, str, int, float, bool)):
                    # Convert primitives to dict
                    normalized.append({'value': item, '_type': type(item).__name__})
                    
                else:
                    # Try to convert other types
                    try:
                        normalized.append({'value': str(item), '_type': 'converted'})
                    except:
                        logger.warning(f"Skipped unconvertible item: {type(item)}")
                        continue
            
            logger.info(f"Normalized {len(normalized)} items")
            
        except Exception as e:
            logger.error(f"Key normalization error: {str(e)}")
            st.session_state.error_log.append(f"Normalization Error: {str(e)}")
        
        return normalized
    
    @staticmethod
    def deduplicate(data_list: List[Dict]) -> List[Dict]:
        """
        Removes duplicate records using hash-based comparison.
        Handles unhashable types gracefully.
        
        Args:
            data_list: List of dictionaries
            
        Returns:
            List of unique dictionaries
        """
        if not data_list:
            return []
        
        seen = set()
        unique_data = []
        
        try:
            for item in data_list:
                try:
                    # Create hash of item for comparison
                    item_str = json.dumps(item, sort_keys=True, default=str)
                    item_hash = hashlib.md5(item_str.encode()).hexdigest()
                    
                    if item_hash not in seen:
                        seen.add(item_hash)
                        unique_data.append(item)
                        
                except (TypeError, ValueError) as e:
                    # If item can't be hashed, keep it
                    logger.debug(f"Could not hash item, keeping it: {str(e)}")
                    unique_data.append(item)
            
            removed = len(data_list) - len(unique_data)
            if removed > 0:
                logger.info(f"Removed {removed} duplicate items")
            
        except Exception as e:
            logger.error(f"Deduplication error: {str(e)}")
            st.session_state.error_log.append(f"Deduplication Error: {str(e)}")
            return data_list
        
        return unique_data
    
    @staticmethod
    def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
        """
        Intelligent missing value handling based on data type and
        missing percentage. Uses multiple strategies.
        
        Args:
            df: DataFrame with potential missing values
            
        Returns:
            DataFrame with handled missing values
        """
        if df.empty:
            return df
        
        try:
            for col in df.columns:
                # Replace common missing indicators
                if df[col].dtype == 'object':
                    missing_indicators = ['', 'NA', 'N/A', 'null', 'NULL', 
                                         'None', 'none', '-', '--', 'nan', 
                                         'NaN', 'missing', 'MISSING']
                    df[col] = df[col].replace(missing_indicators, np.nan)
                
                # Calculate missing percentage
                missing_pct = df[col].isnull().sum() / len(df) * 100
                
                if missing_pct == 0:
                    continue
                
                # Handle numeric columns
                if pd.api.types.is_numeric_dtype(df[col]):
                    if missing_pct < 5:
                        # Low missingness: use median
                        df[col].fillna(df[col].median(), inplace=True)
                    elif missing_pct < 40:
                        # Moderate: forward fill then median
                        df[col].fillna(method='ffill', inplace=True)
                        df[col].fillna(df[col].median(), inplace=True)
                    else:
                        # High missingness: create indicator and fill with sentinel
                        df[f'{col}_was_missing'] = df[col].isnull().astype(int)
                        df[col].fillna(-999, inplace=True)
                
                # Handle categorical/object columns
                elif df[col].dtype == 'object':
                    non_null = df[col].dropna()
                    
                    if len(non_null) == 0:
                        df[col].fillna('missing', inplace=True)
                        continue
                    
                    # Check for complex types
                    sample_value = non_null.iloc[0]
                    
                    if isinstance(sample_value, (list, dict)):
                        # Handle complex types
                        mode_series = df[col].mode()
                        if not mode_series.empty:
                            mode_value = mode_series.iloc[0]
                            df[col] = df[col].apply(
                                lambda x: mode_value if pd.isna(x) else x
                            )
                        else:
                            empty_val = type(sample_value)()
                            df[col].fillna(empty_val, inplace=True)
                    else:
                        # Regular string columns
                        if missing_pct < 5:
                            mode_series = df[col].mode()
                            fill_value = mode_series.iloc[0] if not mode_series.empty else 'unknown'
                            df[col].fillna(fill_value, inplace=True)
                        elif missing_pct < 40:
                            df[col].fillna(method='ffill', inplace=True)
                            mode_series = df[col].mode()
                            fill_value = mode_series.iloc[0] if not mode_series.empty else 'unknown'
                            df[col].fillna(fill_value, inplace=True)
                        else:
                            df[f'{col}_was_missing'] = df[col].isnull().astype(int)
                            df[col].fillna('missing', inplace=True)
            
            logger.info("Missing values handled successfully")
            
        except Exception as e:
            logger.error(f"Missing value handling error: {str(e)}")
            st.session_state.error_log.append(f"Missing Value Error: {str(e)}")
        
        return df
    
    @staticmethod
    def fix_data_types(df: pd.DataFrame) -> pd.DataFrame:
        """
        Infers and converts columns to appropriate data types.
        Attempts numeric and datetime conversions intelligently.
        
        Args:
            df: DataFrame with potential type issues
            
        Returns:
            DataFrame with corrected types
        """
        try:
            for col in df.columns:
                # Skip already converted datetime columns
                if pd.api.types.is_datetime64_any_dtype(df[col]):
                    continue
                
                # Try numeric conversion
                try:
                    numeric_col = pd.to_numeric(df[col], errors='coerce')
                    # Only convert if >50% are numeric
                    if numeric_col.notna().sum() / len(df) > 0.5:
                        df[col] = numeric_col
                        continue
                except:
                    pass
                
                # Try datetime conversion
                if df[col].dtype == 'object':
                    try:
                        datetime_col = pd.to_datetime(df[col], errors='coerce')
                        # Only convert if >50% are valid dates
                        if datetime_col.notna().sum() / len(df) > 0.5:
                            df[col] = datetime_col
                            continue
                    except:
                        pass
                
                # Clean string columns
                if df[col].dtype == 'object':
                    df[col] = df[col].astype(str).str.strip()
            
            logger.info("Data types fixed successfully")
            
        except Exception as e:
            logger.error(f"Data type fixing error: {str(e)}")
            st.session_state.error_log.append(f"Type Conversion Error: {str(e)}")
        
        return df
    
    @staticmethod
    def remove_outliers(df: pd.DataFrame, method: str = 'iqr', 
                       threshold: float = 1.5) -> Tuple[pd.DataFrame, int]:
        """
        Removes statistical outliers from numeric columns.
        
        Args:
            df: DataFrame to process
            method: 'iqr' or 'zscore'
            threshold: Threshold for outlier detection
            
        Returns:
            Tuple of (cleaned DataFrame, number of removed rows)
        """
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        initial_rows = len(df)
        
        try:
            for col in numeric_cols:
                if method == 'iqr':
                    Q1 = df[col].quantile(0.25)
                    Q3 = df[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower = Q1 - threshold * IQR
                    upper = Q3 + threshold * IQR
                    df = df[(df[col] >= lower) & (df[col] <= upper)]
                    
                elif method == 'zscore':
                    mean = df[col].mean()
                    std = df[col].std()
                    z_scores = np.abs((df[col] - mean) / std)
                    df = df[z_scores < 3]
            
            removed = initial_rows - len(df)
            logger.info(f"Removed {removed} outlier rows")
            
        except Exception as e:
            logger.error(f"Outlier removal error: {str(e)}")
            st.session_state.error_log.append(f"Outlier Removal Error: {str(e)}")
            return df, 0
        
        return df, removed
    
    def clean_pipeline(self, data_list: List[Any], 
                      remove_outliers_flag: bool = False) -> pd.DataFrame:
        """
        Complete cleaning pipeline with comprehensive error handling.
        Applies all cleaning steps in sequence.
        
        Args:
            data_list: Raw extracted data
            remove_outliers_flag: Whether to remove statistical outliers
            
        Returns:
            Cleaned DataFrame
        """
        try:
            if not data_list:
                logger.warning("Empty data list provided")
                return pd.DataFrame()
            
            # Normalize keys
            data_list = self.normalize_keys(data_list)
            if not data_list:
                return pd.DataFrame()
            
            # Deduplicate
            data_list = self.deduplicate(data_list)
            if not data_list:
                return pd.DataFrame()
            
            # Convert to DataFrame
            df = pd.DataFrame(data_list)
            if df.empty:
                return df
            
            # Remove exact duplicate rows
            initial_rows = len(df)
            df = df.drop_duplicates(keep='first')
            duplicates_removed = initial_rows - len(df)
            
            if duplicates_removed > 0:
                st.session_state.processing_log.append(
                    f"✓ Removed {duplicates_removed} duplicate rows"
                )
            
            # Handle missing values
            df = self.handle_missing_values(df)
            
            # Fix data types
            df = self.fix_data_types(df)
            
            # Remove outliers (optional)
            if remove_outliers_flag:
                df, outliers_removed = self.remove_outliers(df)
                if outliers_removed > 0:
                    st.session_state.processing_log.append(
                        f"✓ Removed {outliers_removed} outlier rows"
                    )
            
            logger.info(f"Cleaning complete: {len(df)} rows, {len(df.columns)} columns")
            return df
            
        except Exception as e:
            logger.error(f"Cleaning pipeline failed: {str(e)}")
            st.session_state.error_log.append(f"Cleaning Pipeline Error: {str(e)}")
            return pd.DataFrame()

# ============================================================================
# SCHEMA INFERENCE CLASS
# ============================================================================

class SchemaInferencer:
    """
    Advanced schema inference with detailed statistics and metadata.
    Detects nested structures, patterns, and relationships.
    """
    
    @staticmethod
    def is_nested(df: pd.DataFrame) -> Tuple[bool, float]:
        """
        Determines if DataFrame contains nested structures and
        calculates nesting complexity score.
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            Tuple of (has_nested, complexity_score)
        """
        nested_count = 0
        total_samples = 0
        
        try:
            for col in df.columns:
                sample = df[col].dropna().head(20)
                for val in sample:
                    total_samples += 1
                    if isinstance(val, (dict, list)):
                        nested_count += 1
                    else:
                        try:
                            parsed = json.loads(str(val))
                            if isinstance(parsed, (dict, list)):
                                nested_count += 1
                        except:
                            pass
            
            if total_samples == 0:
                return False, 0.0
            
            complexity_score = nested_count / total_samples
            has_nested = complexity_score > 0.1
            
            logger.info(f"Nested structure detection: {has_nested} (score: {complexity_score:.2%})")
            return has_nested, complexity_score
            
        except Exception as e:
            logger.error(f"Nested detection error: {str(e)}")
            return False, 0.0
    
    @staticmethod
    def infer_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
        """
        Calculates comprehensive data quality metrics.
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            Dictionary of quality metrics
        """
        try:
            total_cells = len(df) * len(df.columns)
            missing_cells = int(df.isnull().sum().sum())
            
            quality_metrics = {
                'total_rows': len(df),
                'total_columns': len(df.columns),
                'total_cells': total_cells,
                'missing_cells': missing_cells,
                'duplicate_rows': int(df.duplicated().sum()),
                'completeness_percentage': round(
                    (1 - missing_cells / total_cells) * 100 if total_cells > 0 else 100, 
                    2
                ),
                'columns_with_nulls': int((df.isnull().sum() > 0).sum()),
                'memory_usage_mb': round(df.memory_usage(deep=True).sum() / 1024 / 1024, 2)
            }
            
            logger.info(f"Data quality: {quality_metrics['completeness_percentage']}% complete")
            return quality_metrics
            
        except Exception as e:
            logger.error(f"Quality metrics error: {str(e)}")
            return {'error': str(e)}
    
    @staticmethod
    def infer_column_constraints(df: pd.DataFrame, col: str) -> Dict[str, Any]:
        """
        Infers constraints and metadata for a specific column.
        
        Args:
            df: DataFrame containing the column
            col: Column name to analyze
            
        Returns:
            Dictionary of constraints
        """
        try:
            constraints = {
                'nullable': bool(df[col].isnull().any()),
                'unique': bool(df[col].nunique() == len(df)),
                'has_duplicates': bool(df[col].duplicated().any()),
                'cardinality': int(df[col].nunique())
            }
            
            # Potential primary key
            if constraints['unique'] and not constraints['nullable']:
                constraints['potential_primary_key'] = True
            else:
                constraints['potential_primary_key'] = False
            
            # Numeric columns - add range constraints
            if pd.api.types.is_numeric_dtype(df[col]):
                constraints['min_value'] = float(df[col].min())
                constraints['max_value'] = float(df[col].max())
                constraints['range'] = float(df[col].max() - df[col].min())
            
            # String columns - add length constraints
            elif df[col].dtype == 'object':
                str_lengths = df[col].astype(str).str.len()
                constraints['min_length'] = int(str_lengths.min())
                constraints['max_length'] = int(str_lengths.max())
                constraints['avg_length'] = round(float(str_lengths.mean()), 2)
            
            return constraints
            
        except Exception as e:
            logger.error(f"Constraint inference error for {col}: {str(e)}")
            return {'error': str(e)}
    
    @staticmethod
    def infer_column_pattern(df: pd.DataFrame, col: str) -> Optional[Dict[str, bool]]:
        """
        Detects common data patterns in columns (email, URL, phone, etc.).
        
        Args:
            df: DataFrame containing the column
            col: Column name to analyze
            
        Returns:
            Dictionary of detected patterns or None
        """
        patterns = {}
        
        try:
            if df[col].dtype != 'object':
                return None
            
            sample = df[col].dropna().head(100).astype(str)
            if len(sample) == 0:
                return None
            
            # Email pattern
            email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
            email_matches = sample.str.match(email_pattern, na=False).sum()
            if email_matches / len(sample) > 0.8:
                patterns['likely_email'] = True
            
            # URL pattern
            url_pattern = r'^https?://'
            url_matches = sample.str.match(url_pattern, na=False).sum()
            if url_matches / len(sample) > 0.8:
                patterns['likely_url'] = True
            
            # Phone pattern
            phone_pattern = r'^\+?[\d\s\-\(\)]{10,}$'
            phone_matches = sample.str.match(phone_pattern, na=False).sum()
            if phone_matches / len(sample) > 0.8:
                patterns['likely_phone'] = True
            
            # Date string pattern
            try:
                date_col = pd.to_datetime(sample, errors='coerce')
                date_matches = date_col.notna().sum()
                if date_matches / len(sample) > 0.8:
                    patterns['likely_date_string'] = True
            except:
                pass
            
            # UUID pattern
            uuid_pattern = r'^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$'
            uuid_matches = sample.str.match(uuid_pattern, na=False).sum()
            if uuid_matches / len(sample) > 0.8:
                patterns['likely_uuid'] = True
            
            return patterns if patterns else None
            
        except Exception as e:
            logger.error(f"Pattern detection error for {col}: {str(e)}")
            return None
    
    @staticmethod
    def infer_schema(df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generates comprehensive schema with statistics and metadata.
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            Complete schema dictionary
        """
        try:
            # Detect nested structures
            has_nested, nesting_score = SchemaInferencer.is_nested(df)
            
            schema = {
                'table_name': 'extracted_data',
                'is_nested': has_nested,
                'nesting_complexity': round(nesting_score, 3),
                'row_count': len(df),
                'column_count': len(df.columns),
                'data_quality': SchemaInferencer.infer_data_quality(df),
                'columns': {},
                'relationships': [],
                'created_at': datetime.now().isoformat()
            }
            
            # Analyze each column
            for col in df.columns:
                col_info = {
                    'dtype': str(df[col].dtype),
                    'null_count': int(df[col].isnull().sum()),
                    'null_percentage': round(float(df[col].isnull().sum() / len(df) * 100), 2),
                    'unique_count': int(df[col].nunique()),
                    'unique_percentage': round(float(df[col].nunique() / len(df) * 100), 2),
                    'sample_values': df[col].dropna().head(3).tolist()
                }
                
                # Add constraints
                col_info['constraints'] = SchemaInferencer.infer_column_constraints(df, col)
                
                # Add pattern recognition
                patterns = SchemaInferencer.infer_column_pattern(df, col)
                if patterns:
                    col_info['patterns'] = patterns
                
                # Determine SQL type
                if pd.api.types.is_integer_dtype(df[col]):
                    col_info['sql_type'] = 'INTEGER'
                elif pd.api.types.is_float_dtype(df[col]):
                    col_info['sql_type'] = 'REAL'
                elif pd.api.types.is_datetime64_any_dtype(df[col]):
                    col_info['sql_type'] = 'TIMESTAMP'
                elif pd.api.types.is_bool_dtype(df[col]):
                    col_info['sql_type'] = 'BOOLEAN'
                else:
                    if df[col].dtype == 'object':
                        max_len = df[col].astype(str).str.len().max()
                        col_info['sql_type'] = f'VARCHAR({min(max_len + 50, 1000)})'
                    else:
                        col_info['sql_type'] = 'TEXT'
                
                # Statistics for numeric columns
                if pd.api.types.is_numeric_dtype(df[col]):
                    col_info['stats'] = {
                        'min': float(df[col].min()),
                        'max': float(df[col].max()),
                        'mean': float(df[col].mean()),
                        'median': float(df[col].median()),
                        'std': float(df[col].std()),
                        'q1': float(df[col].quantile(0.25)),
                        'q3': float(df[col].quantile(0.75))
                    }
                
                # Value distribution for low-cardinality columns
                if col_info['unique_count'] < 20:
                    value_counts = df[col].value_counts().head(10).to_dict()
                    col_info['value_distribution'] = {
                        str(k): int(v) for k, v in value_counts.items()
                    }
                
                schema['columns'][col] = col_info
            
            # Detect potential relationships
            for col1 in df.columns:
                for col2 in df.columns:
                    if col1 != col2:
                        col1_unique = schema['columns'][col1]['constraints']['unique']
                        col2_unique = schema['columns'][col2]['constraints']['unique']
                        
                        # Check for foreign key relationships
                        if not col1_unique and col2_unique:
                            try:
                                col1_values = set(df[col1].dropna())
                                col2_values = set(df[col2].dropna())
                                
                                if col1_values and col1_values.issubset(col2_values):
                                    schema['relationships'].append({
                                        'type': 'potential_foreign_key',
                                        'from_column': col1,
                                        'to_column': col2,
                                        'confidence': 'high'
                                    })
                            except:
                                pass
            
            logger.info(f"Schema inference complete: {len(schema['columns'])} columns analyzed")
            return schema
            
        except Exception as e:
            logger.error(f"Schema inference failed: {str(e)}")
            st.session_state.error_log.append(f"Schema Inference Error: {str(e)}")
            return {'error': str(e)}
    
    @staticmethod
    def recommend_database(schema: Dict[str, Any]) -> Tuple[str, str, float]:
        """
        Intelligently recommends SQL or NoSQL based on data characteristics.
        
        Args:
            schema: Inferred schema dictionary
            
        Returns:
            Tuple of (database_type, reason, confidence_score)
        """
        try:
            nosql_score = 0.0
            sql_score = 0.0
            reasons = []
            
            # Check for nested structures (strong NoSQL indicator)
            if schema.get('is_nested', False):
                nesting_complexity = schema.get('nesting_complexity', 0)
                nosql_score += nesting_complexity * 40
                reasons.append(f"Nested data detected ({nesting_complexity:.1%} complexity)")
            else:
                sql_score += 30
                reasons.append("Flat relational structure")
            
            # Check column count (many columns favor NoSQL)
            col_count = schema.get('column_count', 0)
            if col_count > 50:
                nosql_score += 20
                reasons.append(f"High column count ({col_count})")
            elif col_count < 20:
                sql_score += 15
                reasons.append("Moderate column count")
            
            # Check data quality (poor quality favors NoSQL)
            quality = schema.get('data_quality', {})
            completeness = quality.get('completeness_percentage', 100)
            if completeness < 70:
                nosql_score += 15
                reasons.append(f"Lower data completeness ({completeness}%)")
            else:
                sql_score += 10
                reasons.append("High data completeness")
            
            # Check for relationships (strong SQL indicator)
            relationships = len(schema.get('relationships', []))
            if relationships > 0:
                sql_score += relationships * 10
                reasons.append(f"Detected {relationships} relationships")
            
            # Check for varied data types (NoSQL indicator)
            columns = schema.get('columns', {})
            unique_types = len(set(col.get('sql_type', '') for col in columns.values()))
            if unique_types > 5:
                nosql_score += 10
                reasons.append("Varied data types")
            
            # Check for list/array fields
            list_fields = sum(1 for col_info in columns.values() 
                            if 'list_items' in str(col_info.get('sample_values', [])))
            if list_fields > 0:
                nosql_score += list_fields * 5
                reasons.append(f"Array/list fields detected ({list_fields})")
            
            # Determine recommendation
            total_score = nosql_score + sql_score
            if total_score == 0:
                return 'SQLite', 'Default choice', 0.5
            
            if nosql_score > sql_score:
                confidence = nosql_score / total_score
                return 'MongoDB', ' | '.join(reasons), confidence
            else:
                confidence = sql_score / total_score
                return 'SQLite', ' | '.join(reasons), confidence
                
        except Exception as e:
            logger.error(f"Database recommendation error: {str(e)}")
            return 'SQLite', 'Error in analysis, defaulting to SQL', 0.5

# ============================================================================
# DATABASE MANAGER CLASS
# ============================================================================

class DatabaseManager:
    """
    Manages database operations for both SQLite and MongoDB.
    Handles connections, data saving, and schema metadata.
    """
    
    def __init__(self, sqlite_path: str = 'etl_data.db', 
                 mongo_uri: str = 'mongodb://localhost:27017/'):
        """
        Initializes database connections.
        
        Args:
            sqlite_path: Path to SQLite database file
            mongo_uri: MongoDB connection URI
        """
        self.sqlite_path = sqlite_path
        self.mongo_uri = mongo_uri
        self.mongo_client = None
        self.mongo_db = None
    
    def save_to_sqlite(self, df: pd.DataFrame, 
                       table_name: str = 'extracted_data') -> Tuple[bool, str]:
        """
        Saves DataFrame to SQLite database with error handling.
        
        Args:
            df: DataFrame to save
            table_name: Target table name
            
        Returns:
            Tuple of (success, message)
        """
        conn = None
        try:
            conn = sqlite3.connect(self.sqlite_path)
            df.to_sql(table_name, conn, if_exists='replace', index=False)
            
            # Verify save
            cursor = conn.cursor()
            cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
            count = cursor.fetchone()[0]
            
            logger.info(f"Saved {count} records to SQLite table '{table_name}'")
            return True, f"✓ Saved {count} records to SQLite table '{table_name}'"
            
        except sqlite3.Error as e:
            logger.error(f"SQLite error: {str(e)}")
            return False, f"✗ SQLite Error: {str(e)}"
        except Exception as e:
            logger.error(f"Unexpected error saving to SQLite: {str(e)}")
            return False, f"✗ Error: {str(e)}"
        finally:
            if conn:
                conn.close()
    
    def save_to_mongodb(self, data: Any, 
                    collection_name: str = 'extracted_data',
                    api_key: Optional[str] = None) -> Tuple[bool, str]:
        """
        Saves data to MongoDB collection with connection handling.
        
        Args:
            data: Data to save (DataFrame or list of dicts)
            collection_name: Target collection name
            api_key: Optional API key for authentication
            
        Returns:
            Tuple of (success, message)
        """
        try:
            # Build connection string with API key if provided
            connection_uri = self.mongo_uri
            if api_key:
                # Parse URI and inject credentials
                pass
            
            # Connect with timeout
            self.mongo_client = MongoClient(
                connection_uri, 
                serverSelectionTimeoutMS=5000,
                connectTimeoutMS=5000
            )
            
            # Test connection
            self.mongo_client.server_info()
            
            self.mongo_db = self.mongo_client['etl_database']
            collection = self.mongo_db[collection_name]
            
            # Convert DataFrame to dict if needed
            if isinstance(data, pd.DataFrame):
                data = data.to_dict('records')
            
            if not data:
                return False, "✗ No data to save"
            
            # Clear existing and insert new
            collection.delete_many({})
            result = collection.insert_many(data)
            
            count = len(result.inserted_ids)
            logger.info(f"Saved {count} records to MongoDB collection '{collection_name}'")
            return True, f"✓ Saved {count} records to MongoDB collection '{collection_name}'"
            
        except Exception as e:
            error_msg = str(e)
            if "ServerSelectionTimeoutError" in str(type(e).__name__):
                error_msg = "MongoDB connection timeout. Ensure MongoDB is running."
            elif "ConnectionFailure" in str(type(e).__name__):
                error_msg = "Failed to connect to MongoDB. Check connection string."
            else:
                error_msg = f"MongoDB Error: {error_msg}"
            
            logger.error(error_msg)
            return False, f"✗ {error_msg}"
        finally:
            if self.mongo_client:
                self.mongo_client.close()
    
    def save_schema_metadata(self, schema: Dict[str, Any],
                            mongo_api_key: Optional[str] = None) -> Tuple[bool, str]:
        """
        Saves schema metadata to MongoDB for documentation.
        
        Args:
            schema: Schema dictionary to save
            mongo_api_key: Optional API key
            
        Returns:
            Tuple of (success, message)
        """
        try:
            connection_uri = self.mongo_uri
            if mongo_api_key:
                pass
            
            self.mongo_client = MongoClient(
                connection_uri,
                serverSelectionTimeoutMS=5000
            )
            self.mongo_client.server_info()
            
            self.mongo_db = self.mongo_client['etl_database']
            metadata_collection = self.mongo_db['schema_metadata']
            
            # Add timestamp
            schema['saved_at'] = datetime.now().isoformat()
            
            # Insert metadata
            metadata_collection.insert_one(schema)
            
            logger.info("Schema metadata saved successfully")
            return True, "✓ Schema metadata saved to MongoDB"
            
        except Exception as e:
            logger.error(f"Metadata save error: {str(e)}")
            return False, f"✗ Metadata Error: {str(e)}"
        finally:
            if self.mongo_client:
                self.mongo_client.close()

# ============================================================================
# STREAMLIT UI - MAIN APPLICATION
# ============================================================================

def main():
    """
    Main Streamlit application with enhanced UI and error handling.
    """
    
    # Header
    st.markdown('<h1 class="main-header">🔄 Advanced Local ETL Application</h1>', 
                unsafe_allow_html=True)
    
    # Info banner
    st.markdown("""
    <div class="info-box">
    <b>🔒 100% Local Processing - Enterprise-Grade Data Pipeline</b><br>
    This application processes all data locally on your system with zero external API calls. 
    Upload mixed-format files (JSON, HTML, XML, text) for intelligent extraction, transformation, 
    automated schema inference, and smart database routing.
    </div>
    """, unsafe_allow_html=True)
    
# ========================================================================
# SIDEBAR CONFIGURATION
# ========================================================================
    
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        st.subheader("📊 Database Settings")
        sqlite_path = st.text_input(
            "SQLite Database Path", 
            value="etl_data.db",
            help="Local SQLite database file path"
        )
        
        st.subheader("🍃 MongoDB Settings")
        mongo_uri = st.text_input(
            "MongoDB URI", 
            value="mongodb://localhost:27017/",
            help="MongoDB connection string"
        )
        mongo_api_key = st.text_input(
            "MongoDB API Key (Optional)", 
            type="password",
            help="Optional authentication key"
        )
        
        st.subheader("🔧 Processing Options")
        remove_outliers = st.checkbox(
            "Remove Statistical Outliers", 
            value=False,
            help="Remove outliers using IQR method"
        )
        
        auto_database_routing = st.checkbox(
            "Smart Database Routing",
            value=True,
            help="Automatically choose SQL or NoSQL based on data structure"
        )
        
        st.markdown("---")
        st.markdown("**📈 Processing Stats**")
        if st.session_state.processed_data is not None:
            st.metric("Rows Processed", len(st.session_state.processed_data))
            st.metric("Columns", len(st.session_state.processed_data.columns))
    
# ========================================================================
# FILE UPLOAD SECTION
# ========================================================================
    
    st.markdown('<h2 class="section-header">📁 Upload Data File</h2>', 
                unsafe_allow_html=True)
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Upload mixed-format file (supports JSON, HTML, XML, TXT, CSV)",
            type=['txt', 'json', 'html', 'htm', 'xml', 'csv', 'log'],
            help="Upload files containing mixed or unstructured data"
        )
    
    with col2:
        if uploaded_file:
            file_size_mb = uploaded_file.size / (1024 * 1024)
            st.metric("File Size", f"{file_size_mb:.2f} MB")
    
    if uploaded_file:
        st.markdown(f"""
        <div class="success-box">
        ✅ <b>File Loaded:</b> {uploaded_file.name} ({uploaded_file.size:,} bytes)
        </div>
        """, unsafe_allow_html=True)
        
# ====================================================================
# PROCESS BUTTON
# ====================================================================
        
        if st.button("🚀 Process Data", type="primary", use_container_width=True):
            # Clear previous logs
            st.session_state.processing_log = []
            st.session_state.error_log = []
            
            with st.spinner("🔄 Processing your data..."):
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                try:
                    # Step 1: Extract
                    status_text.text("📤 Step 1/5: Extracting data from file...")
                    progress_bar.progress(20)
                    
                    file_bytes = uploaded_file.read()
                    extractor = DataExtractor()
                    raw_data = extractor.extract_all(file_bytes)
                    
                    if not raw_data:
                        st.error("❌ No data could be extracted from the file. Please check the file format.")
                        st.stop()
                    
                    st.session_state.processing_log.append(
                        f"✓ Extracted {len(raw_data)} data elements"
                    )
                    
                    # Step 2: Clean
                    status_text.text("🧹 Step 2/5: Cleaning and transforming data...")
                    progress_bar.progress(40)
                    
                    cleaner = DataCleaner()
                    cleaned_df = cleaner.clean_pipeline(raw_data, remove_outliers)
                    
                    if cleaned_df.empty:
                        st.error("❌ No valid data after cleaning. File may be corrupted or empty.")
                        st.stop()
                    
                    st.session_state.processing_log.append(
                        f"✓ Cleaned data: {len(cleaned_df)} rows × {len(cleaned_df.columns)} columns"
                    )
                    
                    # Step 3: Infer Schema
                    status_text.text("🔍 Step 3/5: Inferring schema and analyzing structure...")
                    progress_bar.progress(60)
                    
                    inferencer = SchemaInferencer()
                    schema = inferencer.infer_schema(cleaned_df)
                    st.session_state.inferred_schema = schema
                    
                    # Get database recommendation
                    if auto_database_routing:
                        db_type, reason, confidence = inferencer.recommend_database(schema)
                        st.session_state.processing_log.append(
                            f"✓ Recommended database: {db_type} (confidence: {confidence:.1%})"
                        )
                        st.session_state.processing_log.append(f"  Reason: {reason}")
                    else:
                        db_type = 'MongoDB' if schema['is_nested'] else 'SQLite'
                    
                    st.session_state.processing_log.append(
                        f"✓ Data quality score: {schema['data_quality']['completeness_percentage']}%"
                    )
                    
                    # Step 4: Save to Database
                    status_text.text(f"💾 Step 4/5: Saving to {db_type} database...")
                    progress_bar.progress(80)
                    
                    db_manager = DatabaseManager(sqlite_path, mongo_uri)
                    
                    if db_type == 'MongoDB':
                        # Save to MongoDB
                        success, msg = db_manager.save_to_mongodb(
                            cleaned_df, 
                            'extracted_data',
                            mongo_api_key
                        )
                        st.session_state.processing_log.append(msg)
                    else:
                        # Save to SQLite
                        success, msg = db_manager.save_to_sqlite(
                            cleaned_df,
                            'extracted_data'
                        )
                        st.session_state.processing_log.append(msg)
                    
                    # Step 5: Save Metadata
                    status_text.text("📝 Step 5/5: Saving schema metadata...")
                    progress_bar.progress(100)
                    
                    meta_success, meta_msg = db_manager.save_schema_metadata(
                        schema,
                        mongo_api_key
                    )
                    st.session_state.processing_log.append(meta_msg)
                    
                    st.session_state.processed_data = cleaned_df
                    
                    status_text.text("✅ Processing complete!")
                    st.balloons()
                    st.success("🎉 Data successfully processed and saved!")
                    
                except Exception as e:
                    logger.error(f"Processing failed: {str(e)}")
                    st.error(f"❌ Processing failed: {str(e)}")
                    st.session_state.error_log.append(str(e))
    
# ========================================================================
# RESULTS DISPLAY SECTION
# ========================================================================
    
    if st.session_state.processed_data is not None:
        st.markdown('<h2 class="section-header">📊 Processing Results</h2>', 
                   unsafe_allow_html=True)
        
        # Processing log
        with st.expander("📋 Processing Log", expanded=True):
            for log_entry in st.session_state.processing_log:
                st.text(log_entry)
        
        # Error log (if any)
        if st.session_state.error_log:
            with st.expander("⚠️ Warnings & Errors", expanded=False):
                for error in st.session_state.error_log:
                    st.warning(error)
        
        # Data preview
        st.subheader("📋 Cleaned Data Preview")
        st.dataframe(
            st.session_state.processed_data.head(20), 
            use_container_width=True,
            height=400
        )
        
        # Key metrics
        st.subheader("📈 Key Metrics")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Rows", f"{len(st.session_state.processed_data):,}")
        with col2:
            st.metric("Total Columns", len(st.session_state.processed_data.columns))
        with col3:
            missing = st.session_state.processed_data.isnull().sum().sum()
            st.metric("Missing Values", f"{missing:,}")
        with col4:
            duplicates = st.session_state.processed_data.duplicated().sum()
            st.metric("Duplicate Rows", f"{duplicates:,}")
        
        # Data quality overview
        if st.session_state.inferred_schema and 'data_quality' in st.session_state.inferred_schema:
            st.subheader("🎯 Data Quality Metrics")
            quality = st.session_state.inferred_schema['data_quality']
            quality_df = pd.DataFrame([quality]).T
            quality_df.columns = ['Value']
            st.dataframe(quality_df, use_container_width=True)
        
        # Schema Information
        if st.session_state.inferred_schema:
            st.subheader("🔍 Inferred Schema Details")
            
            with st.expander("📊 Column Information", expanded=False):
                schema_data = []
                for col_name, col_info in st.session_state.inferred_schema.get('columns', {}).items():
                    schema_data.append({
                        'Column': col_name,
                        'Data Type': col_info.get('dtype', 'Unknown'),
                        'SQL Type': col_info.get('sql_type', 'TEXT'),
                        'Null %': f"{col_info.get('null_percentage', 0):.2f}%",
                        'Unique Values': col_info.get('unique_count', 0),
                        'Unique %': f"{col_info.get('unique_percentage', 0):.2f}%"
                    })
                
                if schema_data:
                    schema_df = pd.DataFrame(schema_data)
                    st.dataframe(schema_df, use_container_width=True, height=400)
            
            # Column Statistics
            with st.expander("📈 Statistical Summary", expanded=False):
                for col_name, col_info in st.session_state.inferred_schema.get('columns', {}).items():
                    if 'stats' in col_info:
                        st.markdown(f"**{col_name}**")
                        stats_df = pd.DataFrame([col_info['stats']]).T
                        stats_df.columns = ['Value']
                        st.dataframe(stats_df, use_container_width=True)
                        st.markdown("---")
            
            # Detected Patterns
            with st.expander("🔎 Detected Data Patterns", expanded=False):
                patterns_found = False
                for col_name, col_info in st.session_state.inferred_schema.get('columns', {}).items():
                    if 'patterns' in col_info:
                        patterns_found = True
                        st.markdown(f"**{col_name}:**")
                        for pattern, detected in col_info['patterns'].items():
                            if detected:
                                st.success(f"✓ {pattern.replace('_', ' ').title()}")
                
                if not patterns_found:
                    st.info("No specific patterns detected in the data.")
            
            # Relationships
            if st.session_state.inferred_schema.get('relationships'):
                with st.expander("🔗 Detected Relationships", expanded=False):
                    for rel in st.session_state.inferred_schema['relationships']:
                        st.info(
                            f"{rel['type'].replace('_', ' ').title()}: "
                            f"{rel['from_column']} → {rel['to_column']} "
                            f"(Confidence: {rel['confidence']})"
                        )
            
            # Database Recommendation Details
            with st.expander("🎯 Database Recommendation Analysis", expanded=False):
                db_type, reason, confidence = SchemaInferencer.recommend_database(
                    st.session_state.inferred_schema
                )
                
                st.markdown(f"### Recommended: **{db_type}**")
                st.markdown(f"**Confidence:** {confidence:.1%}")
                st.progress(confidence)
                st.markdown(f"**Reasoning:** {reason}")
                
                # Show key factors
                st.markdown("#### Key Factors:")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Nested Structure", 
                             "Yes" if st.session_state.inferred_schema.get('is_nested') else "No")
                    st.metric("Column Count", 
                             st.session_state.inferred_schema.get('column_count', 0))
                with col2:
                    st.metric("Nesting Complexity", 
                             f"{st.session_state.inferred_schema.get('nesting_complexity', 0):.1%}")
                    st.metric("Relationships", 
                             len(st.session_state.inferred_schema.get('relationships', [])))
        
# ====================================================================
# DOWNLOAD SECTION
# ====================================================================
        
        st.markdown('<h2 class="section-header">💾 Download Options</h2>', 
                   unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            # Download as CSV
            csv_buffer = io.StringIO()
            st.session_state.processed_data.to_csv(csv_buffer, index=False)
            csv_data = csv_buffer.getvalue()
            
            st.download_button(
                label="📥 Download as CSV",
                data=csv_data,
                file_name="processed_data.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        with col2:
            # Download as JSON
            json_data = st.session_state.processed_data.to_json(
                orient='records', 
                indent=2
            )
            
            st.download_button(
                label="📥 Download as JSON",
                data=json_data,
                file_name="processed_data.json",
                mime="application/json",
                use_container_width=True
            )
        
        with col3:
            # Download Schema
            if st.session_state.inferred_schema:
                schema_json = json.dumps(
                    st.session_state.inferred_schema, 
                    indent=2, 
                    default=str
                )
                
                st.download_button(
                    label="📥 Download Schema",
                    data=schema_json,
                    file_name="schema_metadata.json",
                    mime="application/json",
                    use_container_width=True
                )
        
# ====================================================================
# DATA EXPLORATION
# ====================================================================
        
        st.markdown('<h2 class="section-header">🔬 Data Exploration</h2>', 
                   unsafe_allow_html=True)
        
        with st.expander("📊 Column Value Distributions", expanded=False):
            selected_col = st.selectbox(
                "Select column to analyze:",
                st.session_state.processed_data.columns.tolist()
            )
            
            if selected_col:
                col_data = st.session_state.processed_data[selected_col]
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown(f"#### {selected_col} - Basic Info")
                    info_data = {
                        'Data Type': str(col_data.dtype),
                        'Non-Null Count': f"{col_data.notna().sum():,}",
                        'Null Count': f"{col_data.isna().sum():,}",
                        'Unique Values': f"{col_data.nunique():,}",
                        'Memory Usage': f"{col_data.memory_usage(deep=True) / 1024:.2f} KB"
                    }
                    st.json(info_data)
                
                with col2:
                    st.markdown(f"#### {selected_col} - Sample Values")
                    sample_values = col_data.dropna().head(10).tolist()
                    for i, val in enumerate(sample_values, 1):
                        st.text(f"{i}. {val}")
                
                # Show distribution for categorical data
                if col_data.nunique() < 50:
                    st.markdown(f"#### {selected_col} - Value Distribution")
                    value_counts = col_data.value_counts().head(20)
                    st.bar_chart(value_counts)
                
                # Show statistics for numeric data
                if pd.api.types.is_numeric_dtype(col_data):
                    st.markdown(f"#### {selected_col} - Statistical Summary")
                    stats = col_data.describe()
                    st.dataframe(stats.to_frame(), use_container_width=True)

# ============================================================================
# RUN APPLICATION
# ============================================================================

if __name__ == "__main__":
    main()