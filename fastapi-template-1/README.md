# SHL AI Assessment Recommendation API

## Overview
A FastAPI application that recommends SHL assessments based on conversational user requirements.

## Features

- Stateless REST API
- Catalog-backed recommendations
- Clarification questions
- Multi-turn conversations
- Swagger documentation

## Tech Stack

- FastAPI
- Pydantic
- scikit-learn
- Python

## Run

pip install -r requirements.txt

uvicorn app.main:app --reload

Open

http://127.0.0.1:8000/docs

## Endpoints

GET /health

POST /chat