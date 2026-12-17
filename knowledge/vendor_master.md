# Medical Vendor Master (reviewed help)

## How to add a new vendor / naya vendor kaise add kare
Open Store menu, then Medical Vendor Master. Fill Branches, Vendor Name, Contact Number, Drug Licence No.,
GSTIN Number, Status, Country, State, District and City (marked with a star). Verify the contact number with
the Verify button, then press Save. From chat: say "naya vendor add karo" with the details, check the confirm
card and press Confirm.

## How to edit or update a vendor / vendor edit kaise kare
On Medical Vendor Master open the vendor list, press Edit on the vendor's row, change the values and press
Update. From chat: name the vendor and the change, then press Confirm on the card.

## Vendor name already exists error / record already exists
HIS does not allow two vendors with the same name. Search the existing vendor and update it instead, or use
the vendor's full registered name.

## GSTIN invalid error / GSTIN galat bata raha hai
A GSTIN has 15 characters: 2 digit state code, 10 character PAN, 1 entity character, the letter Z and one
check digit. Copy it from the vendor's GST certificate. A single wrong character fails the check digit.

## Why is the City or District dropdown empty / city list khali
Dropdowns depend on each other: choose Country first, then State, then District, then City. If the place is
missing from the list, ask your administrator to add it in the city master.

## Contact number or email Verify / OTP
Press the Verify button next to Contact Number or Email on the screen and enter the OTP sent to it. The
assistant cannot verify OTPs.

## How to stop using a vendor / vendor band karna
Vendors are never deleted. Set Status to Inactive and save.

## Bulk upload of vendors / bahut saare vendor ek saath
Use the Upload button on Medical Vendor Master with the Excel file. Rows are validated first and saved only if
all rows are correct.
