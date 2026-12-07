
pipeline {
    agent any

    stages {
        stage('Checkout') {
            steps {
                checkout scm
            }
        }

        stage('Install Dependencies') {
            steps {
                sh '''
                    python3 -m venv venv
                    . venv/bin/activate
                    pip install --upgrade pip
                    pip install -r requirements.txt
                '''
            }
        }

        stage('Code Formatting - Black') {
            steps {
                sh '''
                    . venv/bin/activate
                    black --check .
                '''
            }
        }

        stage('Code Quality - Flake8') {
            steps {
                sh '''
                    . venv/bin/activate
                    flake8 app.py streamlit_app.py model_pipeline.py main.py pipeline_prefect.py deploiement_prefect.py test_model_pipeline.py
                '''
            }
        }

        stage('Security Scan - Bandit') {
            steps {
                sh '''
                    . venv/bin/activate
                    bandit -r . -x venv
                '''
            }
        }

        stage('Unit Tests - Pytest') {
            steps {
                sh '''
                    . venv/bin/activate
                    pytest -v
                '''
            }
        }

        stage('Docker Build') {
            steps {
                sh '''
                    docker compose build
                '''
            }
        }
    }
}
