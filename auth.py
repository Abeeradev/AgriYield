import json
import hashlib
import streamlit as st

USERS_FILE = "users.json"

def load_users():
    try:
        with open(USERS_FILE, "r") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}

def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def register_user(username, password, name, email):
    users = load_users()
    if username in users:
        return False, "Username already exists"
    if len(password) < 6:
        return False, "Password must be at least 6 characters"
    
    users[username] = {
        "password": hash_password(password),
        "name": name,
        "email": email
    }
    save_users(users)
    return True, "Registration successful"

def login_user(username, password):
    users = load_users()
    if username not in users:
        return False, "Username not found"
    if users[username]["password"] != hash_password(password):
        return False, "Incorrect password"
    
    st.session_state["logged_in"] = True
    st.session_state["username"] = username
    st.session_state["name"] = users[username]["name"]
    return True, "Login successful"

def logout_user():
    for key in ["logged_in", "username", "name"]:
        if key in st.session_state:
            del st.session_state[key]

def is_logged_in():
    return st.session_state.get("logged_in", False)