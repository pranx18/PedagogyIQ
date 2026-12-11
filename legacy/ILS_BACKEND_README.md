# ILS Backend

Install:
npm install

Create `.env` from `.env.example`.

Run:
npm run dev

POST endpoint:
http://localhost:5000/api/profile

Frontend example:

await fetch("http://localhost:5000/api/profile",{
 method:"POST",
 headers:{"Content-Type":"application/json"},
 body:JSON.stringify(profileJSON)
});
