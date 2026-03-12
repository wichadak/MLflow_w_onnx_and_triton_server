import http.client
import sys

# The MLflow server runs on port 5000 inside the container network
conn = http.client.HTTPConnection("localhost", 5000)

try:
    print("Healthcheck: Attempting to connect to http://localhost:5000...")
    # We just need to check if the root path is responding
    conn.request("GET", "/")
    response = conn.getresponse()
    
    # Check for a successful status code (200 OK)
    if response.status == 200:
        print("Healthcheck: MLflow server is healthy.")
        sys.exit(0) # Exit with a success code
    else:
        print(f"Healthcheck: Received status code {response.status}. MLflow not ready.")
        sys.exit(1) # Exit with a failure code

except Exception as e:
    print(f"Healthcheck: Connection failed. MLflow not ready. Error: {e}")
    sys.exit(1) # Exit with a failure code
finally:
    conn.close()
