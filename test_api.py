
import json
import urllib.request

url = "http://127.0.0.1:5000/api/predict"

data = {
    "text": """Education departments across the country are introducing new digital learning programs to improve access to quality education. The initiative will provide schools with smart classrooms, updated computer laboratories, high-speed internet connections, and digital learning materials.

Teachers will receive training on online teaching tools, digital assessments, and educational software. Officials believe that technology can make learning more flexible and give students access to additional study resources outside the classroom.

The program will initially focus on schools that have limited access to educational facilities. Schools will also receive technical support to ensure that teachers and students can use the new systems effectively.

Education experts have welcomed the initiative but have emphasized that technology should support traditional classroom teaching rather than completely replace it. They also recommend policies to protect students' personal information and promote safe use of online platforms.

The government plans to monitor the program through feedback from teachers, students, and parents. The results will be used to improve the system before it is expanded to more schools."""
}

request = urllib.request.Request(
    url,
    data=json.dumps(data).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST"
)

try:
    with urllib.request.urlopen(request) as response:
        print("Status Code:", response.status)
        print("API Response:")
        print(json.dumps(
            json.loads(response.read().decode("utf-8")),
            indent=4
        ))

except Exception as e:
    print("API Error:", e)
