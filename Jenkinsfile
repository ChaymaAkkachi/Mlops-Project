// The same pipeline as .github/workflows/ci.yml, for Jenkins
pipeline {
    agent any

    options {
        timestamps()
        disableConcurrentBuilds()
    }

    environment {
        IMAGE = 'ghcr.io/chaymaakkachi/readmission-api'
    }

    stages {
        stage('Install') {
            steps {
                sh 'python3 -m venv venv'
                sh 'venv/bin/pip install -r requirements.txt -r requirements-dev.txt'
            }
        }
        stage('Train') {
            steps {
                sh 'venv/bin/python ci/entrainer_ci.py'
            }
        }
        stage('Tests') {
            steps {
                sh 'venv/bin/python -m pytest tests/test_ci.py -v --junitxml=report.xml'
            }
            post {
                // Show the test results in Jenkins, even if a test failed
                always {
                    junit 'report.xml'
                }
            }
        }
        stage('Docker image') {
            steps {
                sh 'docker build -f docker/Dockerfile -t $IMAGE:jenkins-$BUILD_NUMBER .'
            }
        }
        stage('Publish to GHCR') {
            // Only on develop, like GitHub Actions
            when { branch 'develop' }
            steps {
                // The token is stored in Jenkins, never in this file
                withCredentials([usernamePassword(credentialsId: 'github-pat',
                                                  usernameVariable: 'GH_USER',
                                                  passwordVariable: 'GH_TOKEN')]) {
                    sh 'echo "$GH_TOKEN" | docker login ghcr.io -u "$GH_USER" --password-stdin'
                    sh 'docker push $IMAGE:jenkins-$BUILD_NUMBER'
                }
            }
            post {
                always {
                    sh 'docker logout ghcr.io'
                }
            }
        }
    }

    post {
        success { echo 'Pipeline completed successfully' }
        failure { echo 'Pipeline failed: open the log of the red stage' }
    }
}