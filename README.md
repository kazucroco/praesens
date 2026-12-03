# Praesens
Praesens is a facial recognition application designed for use by concierge staff at premium hotel venues. In these sorts of venues, staff are often expected to remember guests' names and purpose of stay to engage in relevant conversation and provide a friendly service. With Praesens, guests can be enrolled into a facial recognition system with their name, stay information, and a simple webcam photo. The webcam video stream remains running so that when an enrolled guest passes by the webcam, the staff is notified with the corresponding information. The goal is to ease the load on staff memory and hopefully provide higher accuracy than memory alone.
## Components / Stack
Praesens is split into 4 components / services:
### `praesens_db`
PostgreSQL in a container. It stores and manages queries for the guest list, activity log, and admins. It should not ever be queried directly, and is isolated to the container network.
### `praesens_db_api`
Exposes the main set of endpoints used by the dashboard. It processes requests and makes the appropriate changes to the database and communications with the recognition server. Relies primarily on FastAPI and psycopg.
### `praesens_recognition`
Creates user embeddings from photos, owns the camera, and runs recognition each frame. It processes each frame of the video stream, generates an embedding on visible users, and compares them with embeddings generated from the enrollment images. Associations between user embeddings and persistent user data (user ID) is built based on information from `praesens_db_api`.
The recognition server itself has an API component used to communicate with the database API and provide a WebSocket endpoint for live events. When a match is found, an event is sent to all WebSocket clients and the event is submitted to the activity log on the database API.

### `praesens_proxy`
Runs a web server called Caddy. Caddy is responsible for setting up SSL, and serves the dashboard and acts as a reverse proxy for `praesens_db_api` and `praesens_recognition`. This ensures that if the Praesens Dashboard is accessed from a device other than the server host (i.e. multiple computers at the reception), communication with the server including user names, bios, and photos are encrypted before being transferred.

## Requirements
The following are fairly strict non-negotiable requirements:
- USB webcam (can be internally wired as USB, such as a laptop webcam).
- Python 3.14 
- Moderately specced x86_64 CPU
	- Tested on a Ryzen 7 5800X and Intel Core i7-1165G7

Highly recommended setup:
- Some Linux-based OS that works with Docker
	- Tested on Fedora 45, Linux kernel version 7.3.6
- Docker 29
- Ports `8000`, `8001`, and `8443` available.

## Running on Linux
Running on Linux is simple as running `docker compose up -d --build` from the repository root directory (where `compose.yml` is located. Note that it will take some time for the recognition server to come online, as it has to download the `buffalo_l` model first (~200 MiB).

## Running on Windows and macOS
One of the containers, `praesens_recognition`, will not work properly on Windows and macOS with the `compose.yml` file provided in the repository. This is because the container needs to have access to a hardware device (webcam) and passthrough varies in method (and difficulty) per platform. To solve this problem, you can run all other services in a container, but then run the recognition component on your host system.

Depending on the system, your hostname may or may not already be defined in an environment variable called `HOSTNAME`. If not, you will need to define this as it's necessary for communication between the application components and SSL.

**Necessary configuration changes**

In `compose.yml`, navigate to the following sections and make these changes:

**`x-common-env:`**
If an environment variable called `HOSTNAME` is not defined by your host, then set it here following the format of `INTERNAL_ADMIN_UN` and `INTERNAL_ADMIN_PW`. Set it to your systems *actual* hostname so its DNS resolves correctly.

**`praesens_db_api: environment: PRAESENS_RECOGNITION_URL`** must be changed to point to your host machine. By default, it is set to `http://praesens_recognition:8001`, which will not resolve if the `praesens_recognition` container is not running. If you are using Docker for the other containers, set it to `http://host.docker.internal:8001`.

**Start the containers**

Finally, to start all other containers from the compose file, run `docker compose up -d --build praesens_db praesens_db_api praesens_proxy`.

**Recognition Server**

First, navigate to the repository root (the folder with `compose.yml`. Running the server from a different directory can cause issues with the image folder structure. 
- Create a Python virtual environment and activate it. 
	- If you do not know how to do this, please read [Python's documentation](https://docs.python.org/3/library/venv.html).
- Install the required files by  running `pip install -r recognition/requirements.txt`
- Once completed, start the server by running `fastapi run recognition/server.py --port 8001`.

Assuming the port is available, the server will start downloading the `buffalo_l` model and start accepting connections.

## Usage / Praesens Dashboard
> Browsers will mark the Praesens Dashboard as insecure, as the certificate / host cannot be verified by an authority. This is because the website runs on a local web server, as opposed to a registered domain.
> If this prevents you from accessing the website, or if the dashboard is not working, you may need to manually import the root certificate from Caddy into your browser. More information is below.

Access the Praesens dashboard by going to `https://{HOSTNAME}.local:8443` in your web browser. Replace `{HOSTNAME}` with the server's hostname (i.e. `https://terra.local:8443`). 
- Before accessing any guest information, you must log in using the credentials defined in `compose.yml`. By default, the credentials are `praesens` for the username and `changeme` for the password.
- To enroll a guest, click **Enroll guest** and fill out all fields. You must capture an image of the guest's face using the built-in camera stream. Then click **Enroll**.
- When a user is matched to an enrolled guest, a notification will appear in the top right of the screen, and an entry is created in the activity log section on the page.
- To check out a guest, click the **Checkout** button next to their entry in the guest list, then **Confirm**.

### Dashboard Troubleshooting
**Certificate issues**

You may need to manually import Caddy as a certificate authority into your browser / device if the dashboard is not playing nicely. To get a copy of the certificate, on the server machine, run `docker cp praesens_proxy:/data/caddy/pki/authorities/local/root.crt .`
This will copy Caddy's certificate to the directory you ran the command from. Then, from the web browser you wish to access the dashboard from, you should be able to manually import a certificate from a file. The process varies per-browser, so it is best to check the documentation for your browser.

**Bad DNS resolution**

In some network environments, `hostname.local` will not properly resolve. If this happens, you may need to manually figure out the local IPv4 address of the server machine on your network, then create an entry in your local `hosts` file.
