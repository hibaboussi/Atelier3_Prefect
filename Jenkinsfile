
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
                    black --check --line-length 79 .
                '''
            }
        }

        stage('Code Quality - Flake8') {
            steps {
                sh '''
                    . venv/bin/activate
                    flake8 . --exclude=venv
                '''
            }
        }

        stage('Security Scan - Bandit') {
            steps {
                sh '''
                    . venv/bin/activate
                    bandit -r . --exclude ./venv,./__pycache__,./test_model_pipeline.py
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
