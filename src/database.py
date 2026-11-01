import sqlite3
import os

class DatabaseManager:
    def __init__(self, db_path):
        self.db_path = db_path
        self.init_db()

    def init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    username TEXT PRIMARY KEY,
                    password TEXT,
                    role TEXT,
                    name TEXT
                )
            ''')
            # Insert default users based on original mock data
            users = [
                ("270719", "123456", "student", "任一文"),
                ("270723", "123456", "student", "孙阳"),
                ("270725", "123456", "student", "李承实"),
                ("270735", "123456", "student", "张元贞"),
                ("270738", "123456", "student", "陆远"),
                ("270741", "123456", "student", "奚震霆"),
                ("270745", "gniqnawgnec", "student", "魏天一"),
                ("admin", "123456", "admin", "管理员")
            ]
            cursor.executemany('''
                INSERT OR IGNORE INTO users (username, password, role, name)
                VALUES (?, ?, ?, ?)
            ''', users)
            
            # Additional tables for team data input
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS entry_flow (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    day TEXT,
                    time_interval TEXT,
                    count INTEGER,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS window_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    window_id INTEGER,
                    event_type TEXT,
                    event_time TEXT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS population_ratios (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    time_period TEXT,
                    ratio REAL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            conn.commit()

    def validate_user(self, username, password):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT username, role, name FROM users WHERE username = ? AND password = ?', (username, password))
            row = cursor.fetchone()
            if row:
                return {'username': row[0], 'role': row[1], 'name': row[2]}
        return None

    def get_latest_ratio(self):
        """Get the latest population ratio for calibration."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT ratio FROM population_ratios ORDER BY timestamp DESC LIMIT 1')
            row = cursor.fetchone()
            if row:
                return row[0]
        return 1.0

    def add_entry_flow(self, day, interval, count):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('INSERT INTO entry_flow (day, time_interval, count) VALUES (?, ?, ?)', (day, interval, count))
            conn.commit()

    def add_window_event(self, window_id, event_type, event_time):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('INSERT INTO window_events (window_id, event_type, event_time) VALUES (?, ?, ?)', (window_id, event_type, event_time))
            conn.commit()

    def add_population_ratio(self, time_period, ratio):
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('INSERT INTO population_ratios (time_period, ratio) VALUES (?, ?)', (time_period, ratio))
            conn.commit()
