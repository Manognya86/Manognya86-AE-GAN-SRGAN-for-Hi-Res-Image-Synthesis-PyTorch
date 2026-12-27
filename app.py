# app.py
# Starts the same server as deploy.py, for "python app.py" and "flask run"

def create_app():
    from deploy import initialize_app
    from routes import app  # the app of deploy.py with all its pages

    # Create tables and admin user
    initialize_app()

    return app

if __name__ == '__main__':
    app = create_app()
    app.run(debug=True)
