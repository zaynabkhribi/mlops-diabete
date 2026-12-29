pipeline {
    agent any
    triggers { githubPush() }
    stages {
        stage('Installation') {
            steps {
                sh 'python3 -m venv venv && . venv/bin/activate && pip install -r requirements-dev.txt'
            }
        }
        stage('Modele') {
            steps { sh '. venv/bin/activate && python -m ci.entrainer_ci' }
        }
        stage('Tests') {
            steps { sh '. venv/bin/activate && python -m pytest -v' }
        }
        stage('Image') {
            steps { sh 'docker build -f docker/Dockerfile -t diabetes-api:${BUILD_NUMBER} .' }
        }
    }
}
