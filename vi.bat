@echo off
REM VideoIntel CLI wrapper — runs commands inside Docker
REM
REM Usage:
REM   vi extract video.mp4
REM   vi extract --url "https://youtube.com/watch?v=..."
REM   vi batch urls.txt
REM   vi watch .\incoming\
REM   vi dashboard
REM   vi setup
REM   vi build          (first time only)
REM   vi up             (start background services)
REM   vi down           (stop everything)
REM   vi shell          (get a bash shell inside the container)

setlocal

set COMPOSE_FILE=%~dp0docker\docker-compose.yml
set PROJECT_DIR=%~dp0

REM Handle special commands that aren't passed to videointel
if "%1"=="build" goto :build
if "%1"=="up" goto :up
if "%1"=="down" goto :down
if "%1"=="shell" goto :shell
if "%1"=="dashboard" goto :dashboard_only
if "%1"=="logs" goto :logs
if "%1"=="" goto :help

REM Everything else: run videointel inside Docker
docker compose -f "%COMPOSE_FILE%" run --rm core %*
goto :eof

:build
echo Building VideoIntel containers (this takes 10-15 min first time)...
docker compose -f "%COMPOSE_FILE%" build
echo.
echo Done! Now run:  vi up
goto :eof

:up
echo Starting background services (dashboard + openface)...
docker compose -f "%COMPOSE_FILE%" up -d dashboard openface
echo.
echo Dashboard:  http://localhost:8080
echo OpenFace:   http://localhost:5001/health
echo.
echo Ready! Run:  vi extract --url "https://youtube.com/watch?v=..."
goto :eof

:down
echo Stopping all services...
docker compose -f "%COMPOSE_FILE%" down
goto :eof

:shell
echo Opening shell in VideoIntel container...
docker compose -f "%COMPOSE_FILE%" run --rm --entrypoint bash core
goto :eof

:dashboard_only
echo Opening dashboard at http://localhost:8080 ...
docker compose -f "%COMPOSE_FILE%" up -d dashboard
start http://localhost:8080
goto :eof

:logs
docker compose -f "%COMPOSE_FILE%" logs -f %2
goto :eof

:help
echo.
echo   VideoIntel - Full Video Intelligence Extraction
echo   ================================================
echo.
echo   FIRST TIME SETUP:
echo     1. Copy .env.example to .env and add your HF_TOKEN
echo     2. vi build
echo     3. vi up
echo.
echo   EXTRACT FROM FILE:
echo     vi extract E:\Videos\meeting.mp4
echo     vi extract E:\Videos\meeting.mp4 -c configs/presets/quick.yaml
echo.
echo   EXTRACT FROM URL:
echo     vi extract --url "https://youtube.com/watch?v=abc123"
echo     vi extract --url "https://youtu.be/abc123"
echo     vi extract --url "https://twitter.com/user/status/123456"
echo.
echo   BATCH PROCESS:
echo     vi batch urls.txt
echo     vi batch E:\Videos\
echo     vi batch "https://youtube.com/playlist?list=PLxxx" --max-videos 5
echo.
echo   WATCH FOLDER:
echo     vi watch E:\Incoming\ --output E:\Results\
echo.
echo   MANAGEMENT:
echo     vi build       Build Docker images (first time)
echo     vi up          Start dashboard + openface services
echo     vi down        Stop everything
echo     vi dashboard   Open dashboard in browser
echo     vi shell       Open bash inside the container
echo     vi logs        View container logs
echo     vi setup       Check dependencies and API keys
echo.
goto :eof
