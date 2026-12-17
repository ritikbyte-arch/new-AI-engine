# Patient Registration (generated from the screen's training lesson)

## Patient Registration: Check for an existing patient
If you already have the UHID, enter it in the search field and press Enter. Use Search Old Patient for the search form. Confirm the match in HIS before creating a new registration.
- UHID Search (Optional): Enter existing UHID and press Enter to load patient details and prevent duplicate registration.
- Search Old Patient (Optional): Opens search dialog by name, mobile, DOB, or UHID.

## Patient Registration: Enter the patient’s name
Select Title and enter First Name as recorded. Enter Middle Name and Last Name when applicable. Title and First Name are required.
- Title (Required): Mandatory salutation (Mr., Ms., Mrs., Baby, Dr.); auto-suggests Gender.
- First Name (Required): Mandatory patient given name.
- Middle Name / Last Name (Optional): Optional family/middle names.

## Patient Registration: Check date of birth and gender
Review the age fields and verify the date of birth and gender against the source provided by the patient. Check any gender value the selected title has filled.
- DOB (Required): Mandatory Date of Birth. Entering DOB auto-calculates Age (Years, Months, Days).
- Age (Yrs / Mos / Days) (Conditional): Editing Age (0–130 yrs, 0–11 mos, 0–31 days) auto-derives DOB relative to today.
- Gender (Required): Mandatory; verify after Title auto-fill.

## Patient Registration: Enter the patient’s contact details
Contact No. (Self) requires 10 digits. If HIS offers a matching patient, verify the match before selecting it. Email is optional and must be in email format when entered. If you select an ID proof type, enter its number.
- Contact No. (Self) (Required): Exactly 10 digits; triggers duplicate mobile lookup.
- ID Proof Type & Number (Conditional): ID Proof Type is optional, but selecting a type makes ID Proof Number required.
- Email (Optional): Optional; must match valid email format if entered.

## Patient Registration: Complete the address and location
Enter the address when available. A six-digit pincode can populate locations when you press Enter. Confirm Country, State, District and City. Those selections are required.
- Pincode (Optional): 6 digits; press Enter to auto-fill Country, State, District, and City.
- Country / State / District / City (Required): All 4 location dropdowns are mandatory even if Pincode is blank.
- Address (Optional): Optional street/premises text.

## Patient Registration: Review coverage and corporate
Select the applicable Corporate. If you select an Insurance Company, review the policy, card and referral fields that appear. Use the information supplied for this registration.
- Corporate (Required): Mandatory payer/corporate selection (e.g. CASH or empaneled corporate).
- Insurance Company (Optional): Optional; selecting reveals Policy No, Policy Card No, Expiry Date, Card Holder, and Referral fields.

## Patient Registration: Review optional details
Open Other Details for emergency contact, patient type and other optional information. The main screen also has controls for photo and documents. Use those only when required for the workflow.
- Emergency Contact No. (Optional): Optional; if entered, must be exactly 10 digits.
- Is International / Passport (Optional): Optional international patient fields inside Other Details.

## Patient Registration: Review before saving
Verify identity, date of birth, gender, contact, location and Corporate. The form shows Create for a new patient or Update for a loaded patient. Always check which action is displayed before using it.
- Create / Update Button (Required): Validates all required and conditional fields against patientRegistrationSchema before saving.
