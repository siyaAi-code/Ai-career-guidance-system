from reportlab.pdfgen import canvas

c = canvas.Canvas("sample_resume.pdf")
c.setFont("Helvetica-Bold", 16)
c.drawString(50, 780, "Aarav Sharma - B.Tech AIML Student")

c.setFont("Helvetica", 12)
c.drawString(50, 740, "Summary: Passionate about Artificial Intelligence and Data Science.")
c.drawString(50, 710, "Technical Skills:")
c.drawString(70, 690, "- Programming: Python, Pandas, NumPy, Machine Learning")
c.drawString(70, 670, "- Databases: SQL, MySQL")
c.drawString(70, 650, "- Core Subjects: Probability, Statistics, Linear Algebra")
c.drawString(70, 630, "- Soft Skills: Communication, Teamwork, Presentation")

c.save()
print("sample_resume.pdf ban gaya hai!")
