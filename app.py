# app.py (Backend - Python with Streamlit)
import streamlit as st
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import time
import matplotlib.pyplot as plt
import tempfile
import os
import json
from io import BytesIO
import sqlite3
from datetime import datetime
import logging
import imutils
from scipy import ndimage
import bcrypt
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.application import MIMEApplication
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
from streamlit_lottie import st_lottie
from streamlit_image_comparison import image_comparison
import pytesseract
from pdf2image import convert_from_bytes
import zipfile
import base64

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set page configuration
st.set_page_config(
    page_title="Automated OMR Evaluation System",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    /* Main styling */
    .main {
        background-color: #f8f9fa;
    }
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 700;
    }
    .sub-header {
        font-size: 2rem;
        color: #ff7f0e;
        margin-bottom: 1rem;
        font-weight: 600;
    }
    .card {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 0.5rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 1rem;
        border-left: 4px solid #1f77b4;
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    .card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 15px rgba(0, 0, 0, 0.1);
    }
    .metric-card {
        background-color: #ffffff;
        padding: 1.5rem;
        border-radius: 0.5rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 1rem;
        text-align: center;
        transition: transform 0.3s ease;
    }
    .metric-card:hover {
        transform: scale(1.02);
    }
    .processing-animation {
        display: flex;
        justify-content: center;
        margin: 2rem 0;
    }
    .bubble {
        width: 20px;
        height: 20px;
        background-color: #1f77b4;
        border-radius: 50%;
        margin: 0 10px;
        animation: pulse 1.5s infinite ease-in-out;
    }
    .bubble:nth-child(2) {
        animation-delay: 0.3s;
        background-color: #ff7f0e;
    }
    .bubble:nth-child(3) {
        animation-delay: 0.6s;
        background-color: #2ca02c;
    }
    @keyframes pulse {
        0%, 100% { transform: scale(1); opacity: 1; }
        50% { transform: scale(1.5); opacity: 0.7; }
    }
    .success-box {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        border-left: 4px solid #28a745;
    }
    .warning-box {
        background-color: #fff3cd;
        color: #856404;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        border-left: 4px solid #ffc107;
    }
    .error-box {
        background-color: #f8d7da;
        color: #721c24;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        border-left: 4px solid #dc3545;
    }
    .info-box {
        background-color: #d1ecf1;
        color: #0c5460;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
        border-left: 4px solid #17a2b8;
    }
    /* Sidebar styling */
    .css-1d391kg { 
        background-color: #1f77b4; 
    }
    .css-1d391kg h1, .css-1d391kg h2, .css-1d391kg h3 {
        color: white !important;
    }
    /* Button styling */
    .stButton button {
        background-color: #1f77b4;
        color: white;
        border-radius: 0.5rem;
        padding: 0.5rem 1rem;
        border: none;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton button:hover {
        background-color: #1666a0;
        color: white;
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
    }
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #f0f2f6;
        border-radius: 4px 4px 0px 0px;
        padding: 10px 16px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1f77b4;
        color: white;
    }
    /* Mobile responsive */
    @media (max-width: 768px) {
        .main-header {
            font-size: 2rem;
        }
        .sub-header {
            font-size: 1.5rem;
        }
    }
    /* Custom animations */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .fade-in {
        animation: fadeIn 0.8s ease forwards;
    }
    /* Gradient backgrounds */
    .gradient-bg {
        background: linear-gradient(135deg, #1f77b4 0%, #ff7f0e 100%);
        color: white;
        padding: 2rem;
        border-radius: 0.5rem;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

class OMRProcessor:
    def __init__(self):
        self.config = {
            'auto_rotate': True,
            'perspective_correction': True,
            'enhance_contrast': True,
            'noise_reduction': True,
            'detection_confidence': 0.7,
            'save_debug': False,
            'bubble_detection_method': 'adaptive',  # 'adaptive' or 'contour'
            'adaptive_block_size': 25,
            'adaptive_c': 10
        }
        self.last_processed_image = None
        self.debug_images = []
        
    def set_config(self, config):
        self.config.update(config)
        
    def process_image(self, image, answer_key):
        """Process an OMR image and return results"""
        try:
            # Convert to grayscale if needed
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image
            
            # Preprocess image
            processed = self.preprocess_image(gray)
            
            # Detect OMR sheet and correct perspective
            corrected, transformation_applied = self.detect_and_correct(processed, image)
            
            # Extract bubbles and detect marks
            bubbles, coordinates, question_mapping = self.extract_bubbles(corrected)
            
            # Evaluate against answer key
            results = self.evaluate_answers(bubbles, question_mapping, answer_key)
            
            # Create visualization
            self.last_processed_image = self.create_visualization(image, corrected, coordinates, results)
            
            return results
            
        except Exception as e:
            logger.error(f"Error processing image: {str(e)}")
            raise
            
    def preprocess_image(self, image):
        """Preprocess the image for better detection"""
        # Apply Gaussian blur to reduce noise
        if self.config['noise_reduction']:
            image = cv2.GaussianBlur(image, (5, 5), 0)
        
        # Enhance contrast
        if self.config['enhance_contrast']:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            image = clahe.apply(image)
        
        # Apply threshold to get binary image
        if self.config['bubble_detection_method'] == 'adaptive':
            image = cv2.adaptiveThreshold(
                image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY_INV, self.config['adaptive_block_size'], 
                self.config['adaptive_c']
            )
        else:
            _, image = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        return image
    
    def detect_and_correct(self, image, original):
        """Detect OMR sheet and correct perspective"""
        # Find contours
        contours, _ = cv2.findContours(image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return original, False
        
        # Find the largest contour (assumed to be the OMR sheet)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Approximate the contour to a polygon
        epsilon = 0.02 * cv2.arcLength(largest_contour, True)
        approx = cv2.approxPolyDP(largest_contour, epsilon, True)
        
        # If we have a quadrilateral, apply perspective transform
        if len(approx) == 4 and self.config['perspective_correction']:
            # Order points and apply perspective transform
            rect = self.order_points(approx.reshape(4, 2))
            dst = np.array([[0, 0], [800, 0], [800, 1000], [0, 1000]], dtype="float32")
            
            # Compute perspective transform matrix and apply it
            M = cv2.getPerspectiveTransform(rect, dst)
            warped = cv2.warpPerspective(original, M, (800, 1000))
            return warped, True
        
        return original, False
    
    def order_points(self, pts):
        """Order points in consistent order: top-left, top-right, bottom-right, bottom-left"""
        rect = np.zeros((4, 2), dtype="float32")
        
        # The top-left point will have the smallest sum, bottom-right largest
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        
        # Top-right point will have smallest difference, bottom-left largest
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        
        return rect
    
    def extract_bubbles(self, image):
        """Extract bubbles from the OMR sheet using more sophisticated approach"""
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
            
        # Apply threshold based on selected method
        if self.config['bubble_detection_method'] == 'adaptive':
            thresh = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                cv2.THRESH_BINARY_INV, self.config['adaptive_block_size'], 
                self.config['adaptive_c']
            )
        else:
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        bubbles = []
        coordinates = []
        question_mapping = {}
        
        # Filter contours by size and shape to find bubbles
        for contour in contours:
            # Get contour properties
            area = cv2.contourArea(contour)
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h
            
            # Calculate circularity
            perimeter = cv2.arcLength(contour, True)
            if perimeter > 0:
                circularity = 4 * np.pi * area / (perimeter * perimeter)
            else:
                circularity = 0
            
            # Filter for bubble-like contours (circular/oval, appropriate size)
            if (50 < area < 500) and (0.7 < aspect_ratio < 1.3) and (circularity > 0.7):
                # Calculate fill percentage
                mask = np.zeros(thresh.shape, dtype="uint8")
                cv2.drawContours(mask, [contour], -1, 255, -1)
                mask = cv2.bitwise_and(thresh, thresh, mask=mask)
                total_pixels = cv2.countNonZero(mask)
                fill_percentage = total_pixels / area
                
                # Map to question and option (this needs customization based on your OMR layout)
                question_num = int((y - 50) / 30)  # Adjust based on your OMR template
                option_num = int((x - 100) / 150)  # Adjust based on your OMR template
                
                if 0 <= question_num < 100 and 0 <= option_num < 4:
                    bubbles.append((question_num, option_num, fill_percentage))
                    coordinates.append((x, y, w, h))
                    
                    if question_num not in question_mapping:
                        question_mapping[question_num] = []
                    question_mapping[question_num].append((option_num, fill_percentage))
        
        return bubbles, coordinates, question_mapping
    
    def evaluate_answers(self, bubbles, question_mapping, answer_key):
        """Evaluate detected bubbles against answer key"""
        results = {
            'student_id': 'Unknown',
            'student_name': 'Unknown',
            'version': 'Unknown',
            'subject_scores': {
                'Subject_1': 0, 'Subject_2': 0, 'Subject_3': 0, 
                'Subject_4': 0, 'Subject_5': 0
            },
            'subject_names': {
                'Subject_1': 'Data Analytics',
                'Subject_2': 'AI/ML',
                'Subject_3': 'Data Science',
                'Subject_4': 'Generative AI',
                'Subject_5': 'Placement Prep'
            },
            'total_score': 0,
            'answers': {},
            'confidence_scores': {},
            'processing_time': time.time(),
            'bubbles_detected': len(bubbles)
        }
        
        # Evaluate each question
        for question_num, options in question_mapping.items():
            if question_num >= 100:  # Only 100 questions
                continue
                
            # Find the option with highest fill percentage
            options.sort(key=lambda x: x[1], reverse=True)
            detected_answer = chr(65 + options[0][0])  # Convert to A, B, C, D
            confidence = options[0][1]
            
            # Check if answer is correct
            correct_answer = answer_key.get(question_num, 'X')
            is_correct = detected_answer == correct_answer
            
            results['answers'][question_num] = {
                'detected': detected_answer,
                'correct': correct_answer,
                'is_correct': is_correct,
                'confidence': confidence
            }
            
            results['confidence_scores'][question_num] = confidence
            
            # Update subject scores
            subject_idx = question_num // 20
            subject_key = f'Subject_{subject_idx + 1}'
            if is_correct:
                results['subject_scores'][subject_key] += 1
                results['total_score'] += 1
        
        results['processing_time'] = time.time() - results['processing_time']
        return results
    
    def create_visualization(self, original, processed, coordinates, results):
        """Create visualization of processing results"""
        # Create a copy of the processed image for visualization
        if len(processed.shape) == 2:
            vis_image = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
        else:
            vis_image = processed.copy()
        
        # Draw detected bubbles
        for i, (x, y, w, h) in enumerate(coordinates):
            if i < len(results['answers']):
                question_num = i // 4
                
                # Get answer info
                answer_info = results['answers'].get(question_num, {})
                is_correct = answer_info.get('is_correct', False)
                
                # Determine color based on correctness
                color = (0, 255, 0) if is_correct else (0, 0, 255)  # Green if correct, red if wrong
                
                # Draw circle
                cv2.circle(vis_image, (x + w//2, y + h//2), max(w, h)//2, color, 2)
        
        return vis_image

class DatabaseHandler:
    def __init__(self, db_path="omr_results.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize database with required tables"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Create users table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    password TEXT NOT NULL,
                    role TEXT NOT NULL,
                    email TEXT,
                    created_at TEXT
                )
            ''')
            
            # Create results table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    student_id TEXT,
                    student_name TEXT,
                    sheet_version TEXT,
                    subject_scores TEXT,
                    total_score INTEGER,
                    answers TEXT,
                    confidence_scores TEXT,
                    processing_time REAL,
                    image_path TEXT,
                    bubbles_detected INTEGER
                )
            ''')
            
            # Create configuration table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS configurations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    config_name TEXT,
                    config_value TEXT
                )
            ''')
            
            # Create answer keys table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS answer_keys (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    version TEXT NOT NULL,
                    key_data TEXT NOT NULL,
                    created_at TEXT
                )
            ''')
            
            # Insert default admin user if not exists
            cursor.execute("SELECT COUNT(*) FROM users WHERE username = 'admin'")
            if cursor.fetchone()[0] == 0:
                hashed_password = bcrypt.hashpw("admin123".encode('utf-8'), bcrypt.gensalt())
                cursor.execute(
                    "INSERT INTO users (username, password, role, email, created_at) VALUES (?, ?, ?, ?, ?)",
                    ("admin", hashed_password, "admin", "admin@innomatics.com", datetime.now().isoformat())
                )
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Error initializing database: {str(e)}")
            raise
    
    def authenticate_user(self, username, password):
        """Authenticate user credentials"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute("SELECT password, role FROM users WHERE username = ?", (username,))
            result = cursor.fetchone()
            
            conn.close()
            
            if result and bcrypt.checkpw(password.encode('utf-8'), result[0]):
                return result[1]  # Return role
            return None
            
        except Exception as e:
            logger.error(f"Error authenticating user: {str(e)}")
            return None
    
    def create_user(self, username, password, role, email=None):
        """Create a new user"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            hashed_password = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())
            cursor.execute(
                "INSERT INTO users (username, password, role, email, created_at) VALUES (?, ?, ?, ?, ?)",
                (username, hashed_password, role, email, datetime.now().isoformat())
            )
            
            conn.commit()
            conn.close()
            return True
            
        except Exception as e:
            logger.error(f"Error creating user: {str(e)}")
            return False
    
    def save_results(self, results, image_path=None):
        """Save processing results to database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            for result in results:
                cursor.execute('''
                    INSERT INTO results 
                    (timestamp, student_id, student_name, sheet_version, subject_scores, 
                     total_score, answers, confidence_scores, processing_time, image_path, bubbles_detected)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    datetime.now().isoformat(),
                    result.get('student_id', 'Unknown'),
                    result.get('student_name', 'Unknown'),
                    result.get('version', 'Unknown'),
                    json.dumps(result.get('subject_scores', {})),
                    result.get('total_score', 0),
                    json.dumps(result.get('answers', {})),
                    json.dumps(result.get('confidence_scores', {})),
                    result.get('processing_time', 0.0),
                    image_path,
                    result.get('bubbles_detected', 0)
                ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Error saving results: {str(e)}")
            raise
    
    def get_results_by_student_id(self, student_id):
        """Get results for a specific student"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT timestamp, student_id, student_name, sheet_version, 
                       subject_scores, total_score, answers, confidence_scores, bubbles_detected
                FROM results 
                WHERE student_id = ?
                ORDER BY timestamp DESC
            ''', (student_id,))
            
            rows = cursor.fetchall()
            results = []
            
            for row in rows:
                results.append({
                    'timestamp': row[0],
                    'student_id': row[1],
                    'student_name': row[2],
                    'version': row[3],
                    'subject_scores': json.loads(row[4]),
                    'total_score': row[5],
                    'answers': json.loads(row[6]),
                    'confidence_scores': json.loads(row[7]),
                    'bubbles_detected': row[8]
                })
            
            conn.close()
            return results
            
        except Exception as e:
            logger.error(f"Error retrieving results: {str(e)}")
            return []
    
    def get_latest_results(self, limit=50):
        """Get the most recent results from database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT timestamp, student_id, student_name, sheet_version, 
                       subject_scores, total_score, answers, confidence_scores, bubbles_detected
                FROM results 
                ORDER BY timestamp DESC 
                LIMIT ?
            ''', (limit,))
            
            rows = cursor.fetchall()
            results = []
            
            for row in rows:
                results.append({
                    'timestamp': row[0],
                    'student_id': row[1],
                    'student_name': row[2],
                    'version': row[3],
                    'subject_scores': json.loads(row[4]),
                    'total_score': row[5],
                    'answers': json.loads(row[6]),
                    'confidence_scores': json.loads(row[7]),
                    'bubbles_detected': row[8]
                })
            
            conn.close()
            return results
            
        except Exception as e:
            logger.error(f"Error retrieving results: {str(e)}")
            return []
    
    def save_answer_key(self, name, version, key_data):
        """Save an answer key to database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO answer_keys (name, version, key_data, created_at)
                VALUES (?, ?, ?, ?)
            ''', (name, version, json.dumps(key_data), datetime.now().isoformat()))
            
            conn.commit()
            conn.close()
            return True
            
        except Exception as e:
            logger.error(f"Error saving answer key: {str(e)}")
            return False
    
    def get_answer_keys(self):
        """Get all answer keys from database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('SELECT id, name, version, key_data, created_at FROM answer_keys')
            rows = cursor.fetchall()
            
            answer_keys = []
            for row in rows:
                answer_keys.append({
                    'id': row[0],
                    'name': row[1],
                    'version': row[2],
                    'key_data': json.loads(row[3]),
                    'created_at': row[4]
                })
            
            conn.close()
            return answer_keys
            
        except Exception as e:
            logger.error(f"Error retrieving answer keys: {str(e)}")
            return []
    
    def delete_result(self, result_id):
        """Delete a result from database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('DELETE FROM results WHERE id = ?', (result_id,))
            
            conn.commit()
            conn.close()
            return True
            
        except Exception as e:
            logger.error(f"Error deleting result: {str(e)}")
            return False
    
    def clear_database(self):
        """Clear all results from database"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('DELETE FROM results')
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Error clearing database: {str(e)}")
            raise
    
    def export_backup(self):
        """Export database as JSON backup"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('SELECT * FROM results')
            rows = cursor.fetchall()
            
            # Get column names
            column_names = [description[0] for description in cursor.description]
            
            # Convert to list of dictionaries
            data = []
            for row in rows:
                data.append(dict(zip(column_names, row)))
            
            conn.close()
            
            return json.dumps(data, indent=2)
            
        except Exception as e:
            logger.error(f"Error exporting backup: {str(e)}")
            raise

class EmailService:
    def __init__(self, smtp_server, smtp_port, username, password):
        self.smtp_server = smtp_server
        self.smtp_port = smtp_port
        self.username = username
        self.password = password
    
    def send_results(self, to_email, student_name, results, attachment_path=None):
        """Send results via email"""
        try:
            # Create message
            msg = MIMEMultipart()
            msg['From'] = self.username
            msg['To'] = to_email
            msg['Subject'] = f"OMR Evaluation Results for {student_name}"
            
            # Create HTML content
            html = f"""
            <html>
            <body>
                <h2>OMR Evaluation Results</h2>
                <p>Dear {student_name},</p>
                <p>Your OMR sheet has been evaluated. Here are your results:</p>
                <table border="1" cellpadding="5">
                    <tr>
                        <th>Subject</th>
                        <th>Score</th>
                    </tr>
            """
            
            for subject, score in results.get('subject_scores', {}).items():
                subject_name = results.get('subject_names', {}).get(subject, subject)
                html += f"""
                    <tr>
                        <td>{subject_name}</td>
                        <td>{score}/20</td>
                    </tr>
                """
            
            html += f"""
                    <tr>
                        <td><strong>Total Score</strong></td>
                        <td><strong>{results.get('total_score', 0)}/100</strong></td>
                    </tr>
                </table>
                <p>Thank you for using our OMR evaluation system.</p>
                <p>Best regards,<br>Innomatics Research Labs</p>
            </body>
            </html>
            """
            
            msg.attach(MIMEText(html, 'html'))
            
            # Add attachment if provided
            if attachment_path and os.path.exists(attachment_path):
                with open(attachment_path, "rb") as f:
                    part = MIMEApplication(f.read(), Name=os.path.basename(attachment_path))
                part['Content-Disposition'] = f'attachment; filename="{os.path.basename(attachment_path)}"'
                msg.attach(part)
            
            # Send email
            server = smtplib.SMTP(self.smtp_server, self.smtp_port)
            server.starttls()
            server.login(self.username, self.password)
            server.send_message(msg)
            server.quit()
            
            return True
            
        except Exception as e:
            logger.error(f"Error sending email: {str(e)}")
            return False

# Initialize session state variables
if 'processed_data' not in st.session_state:
    st.session_state.processed_data = None
if 'answer_key' not in st.session_state:
    st.session_state.answer_key = {
        'Version_A': {i: chr(65 + (i % 4)) for i in range(100)},
        'Version_B': {i: chr(65 + ((i+1) % 4)) for i in range(100)},
        'Version_C': {i: chr(65 + ((i+2) % 4)) for i in range(100)},
        'Version_D': {i: chr(65 + ((i+3) % 4)) for i in range(100)}
    }
if 'uploaded_image' not in st.session_state:
    st.session_state.uploaded_image = None
if 'uploaded_files' not in st.session_state:
    st.session_state.uploaded_files = None
if 'current_answer_key' not in st.session_state:
    st.session_state.current_answer_key = st.session_state.answer_key['Version_A']
if 'db_handler' not in st.session_state:
    st.session_state.db_handler = DatabaseHandler()
if 'omr_processor' not in st.session_state:
    st.session_state.omr_processor = OMRProcessor()
if 'user_role' not in st.session_state:
    st.session_state.user_role = None
if 'username' not in st.session_state:
    st.session_state.username = None
if 'email_service' not in st.session_state:
    # Initialize with dummy credentials - should be configured properly
    st.session_state.email_service = EmailService("smtp.gmail.com", 587, "your_email@gmail.com", "your_password")
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'camera_image' not in st.session_state:
    st.session_state.camera_image = None
if 'current_page' not in st.session_state:
    st.session_state.current_page = "Home"
if 'processing_config' not in st.session_state:
    st.session_state.processing_config = st.session_state.omr_processor.config.copy()

# Create necessary directories
os.makedirs("uploads", exist_ok=True)
os.makedirs("results", exist_ok=True)

def load_lottie_url(url: str):
    try:
        r = requests.get(url)
        if r.status_code != 200:
            return None
        return r.json()
    except:
        return None

def create_sample_omr():
    """Create a sample OMR sheet for testing"""
    # Create a blank image
    img = np.ones((1000, 800, 3), dtype=np.uint8) * 255
    
    # Add header
    cv2.rectangle(img, (50, 50), (750, 150), (0, 0, 0), 2)
    cv2.putText(img, "OMR ANSWER SHEET", (200, 100), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    # Add student info fields
    cv2.rectangle(img, (50, 170), (750, 220), (0, 0, 0), 1)
    cv2.putText(img, "Student ID: ________________", (60, 200), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    # Add bubbles for answers (100 questions, 4 options each)
    for q in range(100):
        y_pos = 250 + (q * 30)
        cv2.putText(img, f"{q+1}.", (60, y_pos+10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        
        # Draw 4 bubbles for each question
        for i, option in enumerate(["A", "B", "C", "D"]):
            x_pos = 100 + (i * 150)
            cv2.circle(img, (x_pos, y_pos), 10, (0, 0, 0), 1)
            cv2.putText(img, option, (x_pos-5, y_pos+5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    
    return img

def create_processed_sample():
    """Create a sample processed OMR sheet with marked answers"""
    img = create_sample_omr()
    
    # Mark some random answers
    rng = np.random.default_rng()
    for q in range(100):
        # Randomly decide if this question should be answered
        if rng.random() > 0.3:  # 70% chance of answering
            y_pos = 250 + (q * 30)
            option = rng.integers(0, 4)  # Random option
            x_pos = 100 + (option * 150)
            
            # Fill the bubble
            cv2.circle(img, (x_pos, y_pos), 8, (0, 0, 0), -1)
    
    return img

def generate_sample_results():
    """Generate sample results for demonstration"""
    return {
        'student_id': 'STU_001',
        'student_name': 'John Doe',
        'version': 'Version_A',
        'subject_scores': {
            'Subject_1': 18, 'Subject_2': 16, 'Subject_3': 20, 
            'Subject_4': 15, 'Subject_5': 19
        },
        'subject_names': {
            'Subject_1': 'Data Analytics',
            'Subject_2': 'AI/ML',
            'Subject_3': 'Data Science',
            'Subject_4': 'Generative AI',
            'Subject_5': 'Placement Prep'
        },
        'total_score': 88,
        'answers': {i: {
            'detected': chr(65 + (i % 4)),
            'correct': chr(65 + (i % 4)),
            'is_correct': True,
            'confidence': 0.9
        } for i in range(100)},
        'confidence_scores': {i: 0.9 for i in range(100)},
        'bubbles_detected': 400
    }

def create_results_dataframe(results):
    """Create a pandas DataFrame from results"""
    data = []
    for sub_key, sub_name in results.get('subject_names', {}).items():
        score = results.get('subject_scores', {}).get(sub_key, 0)
        data.append({
            'Subject': sub_name,
            'Score': score,
            'Max Score': 20,
            'Percentage': f"{(score/20)*100:.1f}%"
        })
    
    return pd.DataFrame(data)

def display_evaluation_results(result):
    """Display detailed evaluation results"""
    st.markdown("### 📊 Evaluation Results")
    
    # Student information
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Student ID", result.get('student_id', 'Unknown'))
    with col2:
        st.metric("Sheet Version", result.get('version', 'Unknown'))
    with col3:
        st.metric("Total Score", f"{result.get('total_score', 0)}/100")
    with col4:
        st.metric("Bubbles Detected", result.get('bubbles_detected', 0))
    
    # Subject-wise scores
    st.markdown("#### 📈 Subject-wise Performance")
    subject_data = []
    for sub_key, sub_name in result.get('subject_names', {}).items():
        score = result.get('subject_scores', {}).get(sub_key, 0)
        subject_data.append({
            'Subject': sub_name,
            'Score': f"{score}/20",
            'Percentage': f"{(score/20)*100:.1f}%"
        })
    
    st.table(pd.DataFrame(subject_data))
    
    # Answer details (expandable)
    with st.expander("View Detailed Answer Analysis"):
        answer_data = []
        for q_num, ans_info in result.get('answers', {}).items():
            answer_data.append({
                'Question': q_num + 1,
                'Your Answer': ans_info.get('detected', ''),
                'Correct Answer': ans_info.get('correct', ''),
                'Status': 'Correct' if ans_info.get('is_correct', False) else 'Incorrect',
                'Confidence': f"{ans_info.get('confidence', 0)*100:.1f}%"
            })
        
        st.dataframe(pd.DataFrame(answer_data), height=300)
    
    # Confidence distribution
    st.markdown("#### 📊 Confidence Distribution")
    conf_values = list(result.get('confidence_scores', {}).values())
    if conf_values:
        fig, ax = plt.subplots()
        ax.hist(conf_values, bins=10, alpha=0.7, color='skyblue')
        ax.set_xlabel('Confidence Score')
        ax.set_ylabel('Number of Questions')
        ax.set_title('Distribution of Answer Confidence')
        st.pyplot(fig)

def check_image_quality(image):
    """Comprehensive image quality check"""
    st.markdown("#### 📷 Image Quality Check")
    
    # Simple quality metrics
    height, width = image.shape[:2]
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Resolution", f"{width}×{height}")
        if width < 1000 or height < 1000:
            st.warning("Low resolution")
        else:
            st.success("Good resolution")
    
    with col2:
        # Check if image is blurry (simple variance of Laplacian)
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if len(image.shape) == 3 else image
            fm = cv2.Laplacian(gray, cv2.CV_64F).var()
            st.metric("Sharpness", f"{fm:.2f}")
            if fm > 100:
                st.success("Image is sharp")
            elif fm > 50:
                st.warning("Slightly blurry")
            else:
                st.error("Image is too blurry")
        except Exception as e:
            st.error("Sharpness detection failed")
            logger.error(f"Sharpness detection error: {str(e)}")
    
    with col3:
        # Check brightness
        try:
            brightness = np.mean(gray)
            st.metric("Brightness", f"{brightness:.2f}")
            if 100 < brightness < 180:
                st.success("Good brightness")
            elif 50 < brightness < 200:
                st.warning("Suboptimal brightness")
            else:
                st.error("Poor lighting conditions")
        except Exception as e:
            st.error("Brightness detection failed")
            logger.error(f"Brightness detection error: {str(e)}")
    
    with col4:
        # Check contrast
        try:
            contrast = np.std(gray)
            st.metric("Contrast", f"{contrast:.2f}")
            if contrast > 50:
                st.success("Good contrast")
            elif contrast > 30:
                st.warning("Low contrast")
            else:
                st.error("Very low contrast")
        except Exception as e:
            st.error("Contrast detection failed")
            logger.error(f"Contrast detection error: {str(e)}")

def login_page():
    """Login page for user authentication"""
    st.markdown("""
    <div class='gradient-bg' style='text-align: center'>
        <h1>🔐 OMR Evaluation System Login</h1>
        <p>Please enter your credentials to access the system</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Lottie animation for login
    lottie_animation = load_lottie_url("https://assets1.lottiefiles.com/packages/lf20_kcsr6fcp.json")
    if lottie_animation:
        st_lottie(lottie_animation, height=200, key="login_animation")
    
    with st.form("login_form"):
        username = st.text_input("Username", placeholder="Enter your username")
        password = st.text_input("Password", type="password", placeholder="Enter your password")
        submit = st.form_submit_button("Login", use_container_width=True)
        
        if submit:
            if not username or not password:
                st.error("Please enter both username and password")
            else:
                role = st.session_state.db_handler.authenticate_user(username, password)
                if role:
                    st.session_state.logged_in = True
                    st.session_state.user_role = role
                    st.session_state.username = username
                    st.success(f"Welcome {username}! You are now logged in as {role}.")
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error("Invalid username or password")
    
    # Demo credentials
    st.info("**Demo Credentials**: admin / admin123")

def show_home():
    """Show home page with overview and instructions"""
    st.markdown("""
    <div class='gradient-bg'>
        <h1 class='main-header'>🏠 Automated OMR Evaluation System</h1>
        <p style='text-align: center; font-size: 1.2rem;'>Advanced computer vision system for automated OMR sheet evaluation</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Lottie animation
    lottie_animation = load_lottie_url("https://assets1.lottiefiles.com/packages/lf20_vyL8Wx.json")
    if lottie_animation:
        st_lottie(lottie_animation, height=200, key="home_animation")
    
    st.markdown("""
    <div class="card fade-in">
        This system automates the evaluation of OMR sheets using computer vision and machine learning techniques. 
        It can process scanned OMR sheets, detect marked answers, compare them with answer keys, and generate detailed reports.
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🚀 How to Use")
        st.markdown("""
        1. **Upload OMR Sheets**: Go to the Upload section to upload single or multiple OMR sheet images
        2. **Configure Answer Key**: Select or upload the appropriate answer key for evaluation
        3. **Process Sheets**: Use the Process section to analyze the OMR sheets
        4. **View Results**: Check the Results Dashboard for detailed evaluation reports
        5. **Export Data**: Download results in various formats for record keeping
        """)
    
    with col2:
        st.markdown("### 📋 System Features")
        st.markdown("""
        - **Batch Processing**: Process multiple OMR sheets simultaneously
        - **Multiple Formats**: Support for various image formats (JPG, PNG, etc.)
        - **Quality Assessment**: Automatic image quality evaluation
        - **Detailed Analytics**: Subject-wise and question-wise performance analysis
        - **Database Storage**: All results are stored for future reference
        - **Export Options**: Download results as CSV, Excel, or PDF reports
        - **Email Reports**: Send results directly to students via email
        """)
    
    st.markdown("---")
    st.markdown("### 🎯 Sample OMR Sheet")
    
    # Generate and display sample OMR sheet
    sample_omr = create_sample_omr()
    st.image(sample_omr, caption="Sample OMR Sheet", use_container_width=True)
    
    if st.button("Generate Sample with Marked Answers", use_container_width=True):
        sample_marked = create_processed_sample()
        st.image(sample_marked, caption="Sample OMR Sheet with Marked Answers", use_container_width=True)
    
    st.markdown("---")
    st.markdown("### 📊 Sample Results")
    
    if st.button("Generate Sample Results", use_container_width=True):
        sample_results = generate_sample_results()
        display_evaluation_results(sample_results)

def show_upload():
    st.markdown('<h2 class="sub-header">📤 Upload OMR Sheets</h2>', unsafe_allow_html=True)
    
    upload_option = st.radio("Select upload method:", 
                            ["Single Image Upload", "Batch Upload (Multiple Images)", "Mobile Camera Capture", "PDF Upload"], 
                            horizontal=True)
    
    if upload_option == "Single Image Upload":
        uploaded_file = st.file_uploader("Choose an OMR sheet image", type=['jpg', 'jpeg', 'png', 'bmp', 'tiff'])
        if uploaded_file is not None:
            try:
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded OMR Sheet", use_container_width=True)
                
                # Store in session state
                st.session_state.uploaded_image = np.array(image)
                st.success("✅ Image uploaded successfully!")
                
                # Check image quality
                check_image_quality(st.session_state.uploaded_image)
            except Exception as e:
                st.error(f"❌ Error loading image: {str(e)}")
                logger.error(f"Image loading error: {str(e)}")
    
    elif upload_option == "Batch Upload (Multiple Images)":
        uploaded_files = st.file_uploader("Choose multiple OMR sheet images", 
                                         type=['jpg', 'jpeg', 'png', 'bmp', 'tiff'], accept_multiple_files=True)
        if uploaded_files:
            try:
                st.success(f"✅ {len(uploaded_files)} images uploaded successfully!")
                # Store in session state
                st.session_state.uploaded_files = uploaded_files
                
                # Display first 3 images
                cols = st.columns(min(3, len(uploaded_files)))
                for i, file in enumerate(uploaded_files[:3]):
                    with cols[i]:
                        image = Image.open(file)
                        st.image(image, caption=f"Image {i+1}", use_container_width=True)
            except Exception as e:
                st.error(f"❌ Error processing uploaded files: {str(e)}")
                logger.error(f"Batch upload error: {str(e)}")
                
    elif upload_option == "Mobile Camera Capture":
        st.info("📱 Use your mobile device camera to capture OMR sheets directly")
        
        # Camera input
        camera_image = st.camera_input("Take a picture of the OMR sheet")
        
        if camera_image is not None:
            try:
                image = Image.open(camera_image)
                st.image(image, caption="Captured OMR Sheet", use_container_width=True)
                
                # Store in session state
                st.session_state.uploaded_image = np.array(image)
                st.session_state.camera_image = camera_image
                st.success("✅ Image captured successfully!")
                
                # Check image quality
                check_image_quality(st.session_state.uploaded_image)
            except Exception as e:
                st.error(f"❌ Error processing camera image: {str(e)}")
                logger.error(f"Camera image error: {str(e)}")
    
    elif upload_option == "PDF Upload":
        uploaded_pdf = st.file_uploader("Upload PDF containing OMR sheets", type=['pdf'])
        if uploaded_pdf is not None:
            try:
                # Convert PDF to images
                images = convert_from_bytes(uploaded_pdf.read())
                st.success(f"✅ PDF converted to {len(images)} images successfully!")
                
                # Store in session state
                st.session_state.uploaded_files = []
                for i, image in enumerate(images):
                    # Convert PIL image to numpy array
                    st.session_state.uploaded_files.append(np.array(image))
                
                # Display first image
                st.image(images[0], caption="First page of PDF", use_container_width=True)
                
            except Exception as e:
                st.error(f"❌ Error processing PDF: {str(e)}")
                logger.error(f"PDF processing error: {str(e)}")
    
    st.markdown("---")
    
    # Answer key management
    st.markdown('<h3 class="sub-header">🔑 Answer Key Configuration</h3>', unsafe_allow_html=True)
    
    version = st.selectbox("Select answer key version", 
                          ["Version_A", "Version_B", "Version_C", "Version_D", "Custom"])
    
    if version == "Custom":
        st.info("Create a custom answer key with 100 questions (0-99) with values A, B, C, or D")
        custom_key = {}
        cols = st.columns(4)
        for i in range(100):
            with cols[i % 4]:
                custom_key[i] = st.selectbox(f"Q{i+1}", ["A", "B", "C", "D"], key=f"q_{i}")
        
        if st.button("Save Custom Answer Key", use_container_width=True):
            st.session_state.answer_key['Custom'] = custom_key
            st.session_state.current_answer_key = custom_key
            st.success("✅ Custom answer key saved successfully!")
    else:
        if st.button("Load Answer Key", key="load_key", use_container_width=True):
            try:
                st.session_state.current_answer_key = st.session_state.answer_key[version]
                st.success(f"✅ Answer key for {version} loaded successfully!")
                
                # Display a sample of the answer key
                st.write("Sample of answer key (first 10 questions):")
                sample_keys = {k: st.session_state.current_answer_key[k] for k in list(st.session_state.current_answer_key.keys())[:10]}
                st.json(sample_keys)
            except Exception as e:
                st.error(f"❌ Error loading answer key: {str(e)}")
                logger.error(f"Answer key loading error: {str(e)}")
    
    # Custom answer key upload
    st.markdown("---")
    st.markdown("### 📝 Custom Answer Key Upload")
    custom_key_file = st.file_uploader("Upload custom answer key (JSON format)", type=['json'])
    
    if custom_key_file is not None:
        try:
            custom_key = json.load(custom_key_file)
            # Validate the custom key
            if len(custom_key) != 100:
                st.error("❌ Answer key must contain exactly 100 questions")
            else:
                st.session_state.answer_key['Custom'] = custom_key
                st.session_state.current_answer_key = custom_key
                st.success("✅ Custom answer key uploaded successfully!")
        except Exception as e:
            st.error(f"❌ Error loading custom answer key: {str(e)}")
            logger.error(f"Custom answer key error: {str(e)}")

def show_process():
    st.markdown('<h2 class="sub-header">⚙️ Process & Evaluate OMR Sheets</h2>', unsafe_allow_html=True)
    
    if st.session_state.uploaded_image is None and st.session_state.uploaded_files is None:
        st.warning("⚠️ Please upload OMR sheets first from the Upload section.")
        return
    
    if st.session_state.current_answer_key is None:
        st.warning("⚠️ Please load an answer key first from the Upload section.")
        return
    
    # Processing options
    st.markdown("### ⚙️ Processing Options")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 🖼️ Image Processing")
        auto_rotate = st.checkbox("Auto-rotate images", value=st.session_state.processing_config['auto_rotate'])
        perspective_correction = st.checkbox("Perspective correction", value=st.session_state.processing_config['perspective_correction'])
        enhance_contrast = st.checkbox("Enhance contrast", value=st.session_state.processing_config['enhance_contrast'])
        noise_reduction = st.checkbox("Noise reduction", value=st.session_state.processing_config['noise_reduction'])
    
    with col2:
        st.markdown("#### 🔍 Detection Settings")
        detection_method = st.radio("Bubble detection method", 
                                   ["Adaptive Threshold", "Contour Detection"],
                                   index=0 if st.session_state.processing_config['bubble_detection_method'] == 'adaptive' else 1)
        
        if detection_method == "Adaptive Threshold":
            block_size = st.slider("Block size", 3, 51, st.session_state.processing_config['adaptive_block_size'], step=2)
            c_value = st.slider("C value", 1, 20, st.session_state.processing_config['adaptive_c'])
        
        detection_confidence = st.slider("Detection confidence threshold", 0.1, 1.0, st.session_state.processing_config['detection_confidence'])
        save_debug = st.checkbox("Save debug images", value=st.session_state.processing_config['save_debug'])
    
    # Update processing config
    st.session_state.processing_config.update({
        'auto_rotate': auto_rotate,
        'perspective_correction': perspective_correction,
        'enhance_contrast': enhance_contrast,
        'noise_reduction': noise_reduction,
        'detection_confidence': detection_confidence,
        'save_debug': save_debug,
        'bubble_detection_method': 'adaptive' if detection_method == "Adaptive Threshold" else 'contour',
        'adaptive_block_size': block_size if detection_method == "Adaptive Threshold" else 25,
        'adaptive_c': c_value if detection_method == "Adaptive Threshold" else 10
    })
    
    if st.button("🚀 Start Processing", type="primary", use_container_width=True):
        try:
            with st.spinner("Processing OMR sheets..."):
                # Show processing animation
                st.markdown("""
                <div class="processing-animation">
                    <div class="bubble"></div>
                    <div class="bubble"></div>
                    <div class="bubble"></div>
                </div>
                """, unsafe_allow_html=True)
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Configure processor
                processor = st.session_state.omr_processor
                processor.set_config(st.session_state.processing_config)
                
                # Process single or multiple images
                if st.session_state.uploaded_files:
                    results = []
                    for i, file in enumerate(st.session_state.uploaded_files):
                        progress = int((i + 1) * 100 / len(st.session_state.uploaded_files))
                        progress_bar.progress(progress)
                        status_text.text(f"🔄 Processing image {i+1} of {len(st.session_state.uploaded_files)} ({progress}%)")
                        
                        if isinstance(file, np.ndarray):
                            image = file
                        else:
                            image = Image.open(file)
                            image = np.array(image)
                            
                        result = processor.process_image(
                            image, 
                            st.session_state.current_answer_key
                        )
                        results.append(result)
                    
                    st.session_state.processed_data = results
                else:
                    result = processor.process_image(
                        st.session_state.uploaded_image, 
                        st.session_state.current_answer_key
                    )
                    st.session_state.processed_data = [result]
                
                # Save results to database
                st.session_state.db_handler.save_results(st.session_state.processed_data)
                
                progress_bar.progress(100)
                status_text.text("✅ Processing complete!")
                
                st.success("🎉 OMR sheets processed successfully!")
                st.balloons()
                
        except Exception as e:
            st.error(f"❌ Error during processing: {str(e)}")
            logger.error(f"Processing error: {str(e)}")
    
    # Show processing preview if available
    if st.session_state.omr_processor.last_processed_image is not None:
        st.markdown("---")
        st.markdown("### 👁️ Processing Preview")
        
        # Image comparison slider
        if st.session_state.uploaded_image is not None:
            image_comparison(
                img1=st.session_state.uploaded_image,
                img2=st.session_state.omr_processor.last_processed_image,
                label1="Original Image",
                label2="Processed Image"
            )
        else:
            st.image(st.session_state.omr_processor.last_processed_image, 
                    caption="Processed OMR Sheet with Detected Marks", use_container_width=True)
        
        # Show legend for markings
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("🟢 **Green circles**: Correct answers")
        with col2:
            st.markdown("🔴 **Red circles**: Incorrect answers")

def show_results():
    st.markdown('<h2 class="sub-header">📊 Results Dashboard</h2>', unsafe_allow_html=True)
    
    if st.session_state.processed_data is None:
        st.warning("⚠️ No processed data available. Please process OMR sheets first.")
        return
    
    # Display results for each processed sheet
    for i, result in enumerate(st.session_state.processed_data):
        st.markdown(f"### 📝 Result #{i+1}")
        
        # Create tabs for different views
        tab1, tab2, tab3, tab4, tab5 = st.tabs(["📈 Summary", "📋 Details", "📊 Analytics", "🖼️ Image", "📧 Email"])
        
        with tab1:
            display_evaluation_results(result)
        
        with tab2:
            st.markdown("#### 📋 Detailed Answer Analysis")
            answer_df = pd.DataFrame([
                {
                    'Question': q+1,
                    'Your Answer': info['detected'],
                    'Correct Answer': info['correct'],
                    'Status': '✅ Correct' if info['is_correct'] else '❌ Incorrect',
                    'Confidence': f"{info['confidence']*100:.1f}%"
                }
                for q, info in result['answers'].items()
            ])
            st.dataframe(answer_df, height=400, use_container_width=True)
        
        with tab3:
            st.markdown("#### 📊 Performance Analytics")
            
            # Subject-wise performance chart
            subjects = list(result['subject_names'].values())
            scores = list(result['subject_scores'].values())
            
            fig, ax = plt.subplots(figsize=(10, 6))
            bars = ax.bar(subjects, scores, color=['#ff6b6b', '#4ecdc4', '#45b7d1', '#f9ca24', '#6c5ce7'])
            ax.set_ylabel('Score')
            ax.set_title('Subject-wise Performance')
            ax.set_ylim(0, 20)
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                        f'{int(height)}/20', ha='center', va='bottom')
            
            plt.xticks(rotation=45, ha='right')
            st.pyplot(fig)
            
            # Confidence distribution
            st.markdown("#### 📈 Confidence Distribution")
            confidences = list(result['confidence_scores'].values())
            fig2, ax2 = plt.subplots(figsize=(10, 4))
            ax2.hist(confidences, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
            ax2.set_xlabel('Confidence Score')
            ax2.set_ylabel('Frequency')
            ax2.set_title('Distribution of Answer Confidence')
            st.pyplot(fig2)
        
        with tab4:
            if st.session_state.omr_processor.last_processed_image is not None:
                st.image(st.session_state.omr_processor.last_processed_image, 
                        caption="Processed OMR Sheet", use_container_width=True)
            else:
                st.info("No processed image available for display")
        
        with tab5:
            st.markdown("#### 📧 Email Results")
            email_address = st.text_input("Email Address", placeholder="Enter email address to send results")
            
            if st.button("Send Results via Email", use_container_width=True):
                if email_address:
                    try:
                        # Create a temporary file for the results
                        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tmp_file:
                            # Create a simple PDF report (in a real app, you'd use a proper PDF library)
                            # For now, we'll just save the image
                            if st.session_state.omr_processor.last_processed_image is not None:
                                cv2.imwrite(tmp_file.name, st.session_state.omr_processor.last_processed_image)
                            
                            # Send email
                            success = st.session_state.email_service.send_results(
                                email_address, 
                                result.get('student_name', 'Student'), 
                                result,
                                tmp_file.name
                            )
                            
                            if success:
                                st.success("✅ Email sent successfully!")
                            else:
                                st.error("❌ Failed to send email")
                        
                        # Clean up
                        os.unlink(tmp_file.name)
                    except Exception as e:
                        st.error(f"❌ Error sending email: {str(e)}")
                else:
                    st.error("Please enter an email address")
        
        st.markdown("---")
    
    # Export options
    st.markdown("### 💾 Export Results")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if st.button("📄 Export as CSV", use_container_width=True):
            try:
                # Convert results to CSV
                all_data = []
                for result in st.session_state.processed_data:
                    row = {
                        'student_id': result.get('student_id', 'Unknown'),
                        'student_name': result.get('student_name', 'Unknown'),
                        'version': result.get('version', 'Unknown'),
                        'total_score': result.get('total_score', 0)
                    }
                    # Add subject scores
                    for sub_key, score in result.get('subject_scores', {}).items():
                        row[result['subject_names'][sub_key]] = score
                    all_data.append(row)
                
                df = pd.DataFrame(all_data)
                csv = df.to_csv(index=False)
                st.download_button(
                    label="Download CSV",
                    data=csv,
                    file_name="omr_results.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            except Exception as e:
                st.error(f"Error exporting CSV: {str(e)}")
    
    with col2:
        if st.button("📊 Export as Excel", use_container_width=True):
            try:
                # Similar to CSV but Excel format
                all_data = []
                for result in st.session_state.processed_data:
                    row = {
                        'student_id': result.get('student_id', 'Unknown'),
                        'student_name': result.get('student_name', 'Unknown'),
                        'version': result.get('version', 'Unknown'),
                        'total_score': result.get('total_score', 0)
                    }
                    for sub_key, score in result.get('subject_scores', {}).items():
                        row[result['subject_names'][sub_key]] = score
                    all_data.append(row)
                
                df = pd.DataFrame(all_data)
                excel_buffer = BytesIO()
                df.to_excel(excel_buffer, index=False)
                excel_buffer.seek(0)
                
                st.download_button(
                    label="Download Excel",
                    data=excel_buffer,
                    file_name="omr_results.xlsx",
                    mime="application/vnd.ms-excel",
                    use_container_width=True
                )
            except Exception as e:
                st.error(f"Error exporting Excel: {str(e)}")
    
    with col3:
        if st.button("🗃️ Database Backup", use_container_width=True):
            try:
                backup_data = st.session_state.db_handler.export_backup()
                st.download_button(
                    label="Download Backup",
                    data=backup_data,
                    file_name="omr_backup.json",
                    mime="application/json",
                    use_container_width=True
                )
            except Exception as e:
                st.error(f"Error creating backup: {str(e)}")
    
    with col4:
        if st.button("📦 Export All as ZIP", use_container_width=True):
            try:
                # Create a zip file with all results
                zip_buffer = BytesIO()
                with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
                    # Add CSV
                    all_data = []
                    for result in st.session_state.processed_data:
                        row = {
                            'student_id': result.get('student_id', 'Unknown'),
                            'student_name': result.get('student_name', 'Unknown'),
                            'version': result.get('version', 'Unknown'),
                            'total_score': result.get('total_score', 0)
                        }
                        for sub_key, score in result.get('subject_scores', {}).items():
                            row[result['subject_names'][sub_key]] = score
                        all_data.append(row)
                    
                    df = pd.DataFrame(all_data)
                    csv_data = df.to_csv(index=False)
                    zip_file.writestr('omr_results.csv', csv_data)
                    
                    # Add images if available
                    if st.session_state.omr_processor.last_processed_image is not None:
                        _, img_buffer = cv2.imencode('.png', st.session_state.omr_processor.last_processed_image)
                        zip_file.writestr('processed_image.png', img_buffer.tobytes())
                
                zip_buffer.seek(0)
                
                st.download_button(
                    label="Download ZIP",
                    data=zip_buffer,
                    file_name="omr_results.zip",
                    mime="application/zip",
                    use_container_width=True
                )
            except Exception as e:
                st.error(f"Error creating ZIP: {str(e)}")

def show_history():
    st.markdown('<h2 class="sub-header">📋 Processing History</h2>', unsafe_allow_html=True)
    
    # Get recent results from database
    recent_results = st.session_state.db_handler.get_latest_results(limit=50)
    
    if not recent_results:
        st.info("No processing history available yet.")
        return
    
    # Display history table
    history_data = []
    for result in recent_results:
        history_data.append({
            'Timestamp': result['timestamp'],
            'Student ID': result['student_id'],
            'Name': result['student_name'],
            'Version': result['version'],
            'Total Score': result['total_score'],
            'Bubbles Detected': result['bubbles_detected']
        })
    
    df = pd.DataFrame(history_data)
    st.dataframe(df, height=400, use_container_width=True)
    
    # Statistics
    st.markdown("### 📈 Overall Statistics")
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Total Processed", len(recent_results))
    with col2:
        avg_score = df['Total Score'].mean() if not df.empty else 0
        st.metric("Average Score", f"{avg_score:.1f}/100")
    with col3:
        max_score = df['Total Score'].max() if not df.empty else 0
        st.metric("Highest Score", f"{max_score}/100")
    with col4:
        min_score = df['Total Score'].min() if not df.empty else 0
        st.metric("Lowest Score", f"{min_score}/100")
    with col5:
        avg_bubbles = df['Bubbles Detected'].mean() if not df.empty else 0
        st.metric("Avg Bubbles", f"{avg_bubbles:.1f}")
    
    # Clear history option
    st.markdown("---")
    if st.button("🗑️ Clear All History", type="secondary", use_container_width=True):
        if st.warning("Are you sure you want to clear all history? This action cannot be undone."):
            st.session_state.db_handler.clear_database()
            st.success("History cleared successfully!")
            st.rerun()

def show_analytics():
    st.markdown('<h2 class="sub-header">📈 Advanced Analytics</h2>', unsafe_allow_html=True)
    
    # Get recent results from database
    recent_results = st.session_state.db_handler.get_latest_results(limit=100)
    
    if not recent_results:
        st.info("No data available for analytics yet.")
        return
    
    # Create dataframe for analytics
    analytics_data = []
    for result in recent_results:
        analytics_data.append({
            'Student ID': result['student_id'],
            'Name': result['student_name'],
            'Total Score': result['total_score'],
            'Data Analytics': result['subject_scores'].get('Subject_1', 0),
            'AI/ML': result['subject_scores'].get('Subject_2', 0),
            'Data Science': result['subject_scores'].get('Subject_3', 0),
            'Generative AI': result['subject_scores'].get('Subject_4', 0),
            'Placement Prep': result['subject_scores'].get('Subject_5', 0),
            'Bubbles Detected': result['bubbles_detected']
        })
    
    df = pd.DataFrame(analytics_data)
    
    # Display various analytics charts
    tab1, tab2, tab3, tab4 = st.tabs(["Score Distribution", "Subject Performance", "Trend Analysis", "Bubble Detection Stats"])
    
    with tab1:
        st.markdown("#### Overall Score Distribution")
        fig = px.histogram(df, x="Total Score", nbins=20, 
                          title="Distribution of Total Scores")
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.markdown("#### Subject-wise Performance Comparison")
        subject_cols = ['Data Analytics', 'AI/ML', 'Data Science', 'Generative AI', 'Placement Prep']
        subject_means = df[subject_cols].mean()
        
        fig = px.bar(x=subject_cols, y=subject_means.values,
                    title="Average Scores by Subject",
                    labels={'x': 'Subject', 'y': 'Average Score'})
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.markdown("#### Performance Trends Over Time")
        # Since we don't have actual dates, we'll use the order of results
        df_trend = df.reset_index()
        fig = px.line(df_trend, x=df_trend.index, y="Total Score", 
                     title="Score Trends (Recent Evaluations)")
        st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        st.markdown("#### Bubble Detection Statistics")
        fig = px.scatter(df, x="Bubbles Detected", y="Total Score",
                        title="Bubble Detection vs Total Score",
                        hover_data=["Student ID", "Name"])
        st.plotly_chart(fig, use_container_width=True)

def show_settings():
    st.markdown('<h2 class="sub-header">⚙️ System Settings</h2>', unsafe_allow_html=True)
    
    tab1, tab2, tab3, tab4 = st.tabs(["User Management", "Email Configuration", "System Configuration", "About"])
    
    with tab1:
        st.markdown("#### 👥 User Management")
        
        if st.session_state.user_role != "admin":
            st.warning("Only administrators can access user management.")
        else:
            with st.form("create_user_form"):
                st.markdown("### Create New User")
                new_username = st.text_input("Username")
                new_password = st.text_input("Password", type="password")
                new_role = st.selectbox("Role", ["admin", "user", "evaluator"])
                new_email = st.text_input("Email")
                
                if st.form_submit_button("Create User", use_container_width=True):
                    if st.session_state.db_handler.create_user(new_username, new_password, new_role, new_email):
                        st.success(f"User {new_username} created successfully!")
                    else:
                        st.error("Failed to create user. Username may already exist.")
    
    with tab2:
        st.markdown("#### 📧 Email Configuration")
        
        smtp_server = st.text_input("SMTP Server", value="smtp.gmail.com")
        smtp_port = st.number_input("SMTP Port", value=587)
        email_username = st.text_input("Email Username")
        email_password = st.text_input("Email Password", type="password")
        
        if st.button("Save Email Configuration", use_container_width=True):
            st.session_state.email_service = EmailService(smtp_server, smtp_port, email_username, email_password)
            st.success("Email configuration saved!")
    
    with tab3:
        st.markdown("#### 🔧 System Configuration")
        
        auto_processing = st.checkbox("Enable Auto-processing", value=True)
        result_notifications = st.checkbox("Enable Result Notifications", value=True)
        backup_frequency = st.selectbox("Automatic Backup Frequency", ["Daily", "Weekly", "Monthly", "Never"])
        
        if st.button("Save System Configuration", use_container_width=True):
            st.success("System configuration saved!")
    
    with tab4:
        st.markdown("#### ℹ️ About This System")
        st.markdown("""
        **Automated OMR Evaluation System**  
        Version 2.0  
        
        Developed by Innomatics Research Labs  
        
        This system uses advanced computer vision techniques to automatically evaluate OMR sheets.
        It supports multiple answer key formats, batch processing, and detailed analytics.
        
        **Features:**  
        - Advanced bubble detection algorithms  
        - Perspective correction and image enhancement  
        - Multi-format support (Images, PDFs)  
        - Detailed analytics and reporting  
        - Email integration for result distribution  
        - Secure user management  
        
        **Technology Stack:**  
        - Python, OpenCV, Streamlit  
        - SQLite database  
        - Plotly for visualizations  
        """)

def main():
    """Main application function"""
    
    # Check if user is logged in
    if not st.session_state.logged_in:
        login_page()
        return
    
    # Navigation sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/dusk/64/000000/parse-from-clipboard.png", width=80)
        st.markdown(f"## Welcome, {st.session_state.username}!")
        st.markdown(f"*Role: {st.session_state.user_role}*")
        
        st.markdown("---")
        st.markdown("## Navigation")
        
        # Define navigation options based on user role
        nav_options = ["🏠 Home", "📤 Upload", "⚙️ Process", "📊 Results", "📋 History", "📈 Analytics"]
        
        if st.session_state.user_role == "admin":
            nav_options.append("⚙️ Settings")
        
        nav_options.append("🚪 Logout")
        
        # Navigation selection
        selected_nav = st.radio("Go to", nav_options)
        
        if selected_nav == "🚪 Logout":
            st.session_state.logged_in = False
            st.session_state.user_role = None
            st.session_state.username = None
            st.rerun()
        
        st.markdown("---")
        st.markdown("### 📊 System Status")
        
        # Get system stats
        recent_results = st.session_state.db_handler.get_latest_results()
        st.metric("Processed Sheets", len(recent_results))
        
        if recent_results:
            avg_score = sum(r['total_score'] for r in recent_results) / len(recent_results)
            st.metric("Average Score", f"{avg_score:.1f}/100")
        else:
            st.metric("Average Score", "0/100")
        
        st.metric("Current Answer Key", list(st.session_state.answer_key.keys())[0])
        
        st.markdown("---")
        st.markdown("### ⚙️ Quick Actions")
        if st.button("🔄 Reset System", use_container_width=True):
            st.session_state.processed_data = None
            st.session_state.uploaded_image = None
            st.session_state.uploaded_files = None
            st.success("System reset successfully!")
    
    # Page routing
    if selected_nav == "🏠 Home":
        show_home()
    elif selected_nav == "📤 Upload":
        show_upload()
    elif selected_nav == "⚙️ Process":
        show_process()
    elif selected_nav == "📊 Results":
        show_results()
    elif selected_nav == "📋 History":
        show_history()
    elif selected_nav == "📈 Analytics":
        show_analytics()
    elif selected_nav == "⚙️ Settings":
        show_settings()

if __name__ == "__main__":
    main()