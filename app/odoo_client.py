"""
Odoo HR Attendance API Client

This module handles communication with Odoo's HR Attendance module via XML-RPC.
It supports:
- Employee lookup by name or barcode
- Check-in / Check-out operations
- Attendance status queries

Usage:
    from odoo_client import OdooAttendanceClient
    
    client = OdooAttendanceClient(
        url="https://your-company.odoo.com",
        db="your-database",
        username="your-email@example.com",
        password="your-api-key"  # Use API key, not password
    )
    
    # Check in an employee
    result = client.check_in("John Doe")
    
    # Check out an employee
    result = client.check_out("John Doe")
"""

import xmlrpc.client
import ssl
import socket
from datetime import datetime, timezone
from typing import Optional, Dict, Any, Tuple
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Default timeout for API calls (seconds)
DEFAULT_TIMEOUT = 30


class TimeoutTransport(xmlrpc.client.SafeTransport):
    """XML-RPC transport with timeout and SSL support."""
    
    def __init__(self, timeout=DEFAULT_TIMEOUT, context=None, *args, **kwargs):
        super().__init__(context=context, *args, **kwargs)
        self.timeout = timeout
    
    def make_connection(self, host):
        conn = super().make_connection(host)
        conn.timeout = self.timeout
        return conn


class OdooAttendanceClient:
    """
    Client for interacting with Odoo HR Attendance module.
    """
    
    def __init__(
        self, 
        url: str, 
        db: str, 
        username: str, 
        password: str,
        employee_mapping: Optional[Dict[str, int]] = None,
        verify_ssl: bool = False
    ):
        """
        Initialize the Odoo client.
        
        Args:
            url: Odoo instance URL (e.g., "https://mycompany.odoo.com")
            db: Database name
            username: Odoo username (email)
            password: API key or password (API key recommended)
            employee_mapping: Optional dict mapping face recognition names to Odoo employee IDs
            verify_ssl: Whether to verify SSL certificates (set False for self-signed certs)
        """
        self.url = url.rstrip('/')
        self.db = db
        self.username = username
        self.password = password
        self.uid = None
        self.employee_mapping = employee_mapping or {}
        self.verify_ssl = verify_ssl
        
        # XML-RPC endpoints
        self.common_endpoint = f"{self.url}/xmlrpc/2/common"
        self.object_endpoint = f"{self.url}/xmlrpc/2/object"
        
        # SSL context for self-signed certificates
        if not verify_ssl:
            self._ssl_context = ssl.create_default_context()
            self._ssl_context.check_hostname = False
            self._ssl_context.verify_mode = ssl.CERT_NONE
        else:
            self._ssl_context = None
        
        # Transport with timeout
        self._transport = TimeoutTransport(
            timeout=DEFAULT_TIMEOUT,
            context=self._ssl_context
        )
        
        # Cache for employee lookups
        self._employee_cache: Dict[str, int] = {}
    
    def authenticate(self) -> bool:
        """
        Authenticate with Odoo and get user ID.
        
        Returns:
            True if authentication successful, False otherwise
        """
        try:
            common = xmlrpc.client.ServerProxy(
                self.common_endpoint,
                transport=self._transport
            )
            
            self.uid = common.authenticate(self.db, self.username, self.password, {})
            
            if self.uid:
                logger.info(f"Authenticated with Odoo as user ID: {self.uid}")
                return True
            else:
                logger.error("Authentication failed: Invalid credentials")
                return False
                
        except Exception as e:
            logger.error(f"Authentication error: {e}")
            return False
    
    def _execute(self, model: str, method: str, *args, **kwargs) -> Any:
        """
        Execute a method on an Odoo model.
        
        Args:
            model: Odoo model name (e.g., 'hr.employee')
            method: Method to call (e.g., 'search_read')
            *args: Positional arguments for the method
            **kwargs: Keyword arguments for the method
        
        Returns:
            Result from Odoo
        """
        if not self.uid:
            if not self.authenticate():
                raise Exception("Failed to authenticate with Odoo")
        
        models = xmlrpc.client.ServerProxy(
            self.object_endpoint,
            transport=self._transport
        )
        
        return models.execute_kw(
            self.db, 
            self.uid, 
            self.password,
            model, 
            method, 
            list(args),
            kwargs if kwargs else {}
        )
    
    def get_employee_id(self, name: str) -> Optional[int]:
        """
        Look up an employee ID by name.
        
        First checks the explicit mapping, then the cache, then queries Odoo.
        
        Args:
            name: Employee name (as recognized by face recognition)
        
        Returns:
            Employee ID or None if not found
        """
        # Convert numpy string to regular Python string
        name = str(name)
        
        # Check explicit mapping first
        if name in self.employee_mapping:
            return self.employee_mapping[name]
        
        # Check cache
        if name in self._employee_cache:
            return self._employee_cache[name]
        
        try:
            # Search in Odoo by name (case-insensitive)
            # First search for employee IDs
            employee_ids = self._execute(
                'hr.employee',
                'search',
                [['name', 'ilike', name]],
                limit=1
            )
            
            if not employee_ids:
                logger.warning(f"Employee not found in Odoo: {name}")
                return None
            
            # Then read the employee data
            employees = self._execute(
                'hr.employee',
                'read',
                employee_ids
            )
            
            if employees:
                employee_id = employees[0]['id']
                self._employee_cache[name] = employee_id
                logger.info(f"Found employee '{name}' with ID: {employee_id}")
                return employee_id
            
            return None
                
        except Exception as e:
            logger.error(f"Error looking up employee '{name}': {e}")
            return None
    
    def get_employee_attendance_state(self, employee_id: int) -> str:
        """
        Get the current attendance state of an employee.
        
        Args:
            employee_id: Odoo employee ID
        
        Returns:
            'checked_in' or 'checked_out'
        """
        try:
            employees = self._execute(
                'hr.employee',
                'read',
                [employee_id]
            )
            
            if employees:
                return employees[0].get('attendance_state', 'checked_out')
            return 'checked_out'
            
        except Exception as e:
            logger.error(f"Error getting attendance state: {e}")
            return 'checked_out'
    
    def attendance_action(self, name: str, action: str = "toggle") -> Tuple[bool, str]:
        """
        Perform an attendance action for an employee.
        
        This uses the hr.employee attendance_action_change() method which
        automatically handles check-in or check-out based on current state.
        
        Args:
            name: Employee name (from face recognition)
            action: "toggle" (auto), "check_in", or "check_out"
        
        Returns:
            Tuple of (success: bool, message: str)
        """
        employee_id = self.get_employee_id(name)
        if not employee_id:
            return False, f"Employee '{name}' not found in Odoo"
        
        try:
            current_state = self.get_employee_attendance_state(employee_id)
            
            # If specific action requested, check if it makes sense
            if action == "check_in" and current_state == "checked_in":
                return False, f"{name} is already checked in"
            elif action == "check_out" and current_state == "checked_out":
                return False, f"{name} is already checked out"
            
            # Call the attendance action method
            # This method toggles the attendance state
            result = self._execute(
                'hr.employee',
                'attendance_action_change',
                [employee_id]
            )
            
            # Determine what action was taken
            new_state = "checked_in" if current_state == "checked_out" else "checked_out"
            action_taken = "Check-in" if new_state == "checked_in" else "Check-out"
            
            logger.info(f"Odoo: {action_taken} successful for {name} (ID: {employee_id})")
            return True, f"{action_taken} recorded for {name}"
            
        except Exception as e:
            logger.error(f"Attendance action failed for {name}: {e}")
            return False, f"Error: {str(e)}"
    
    def check_in(self, name: str) -> Tuple[bool, str]:
        """
        Check in an employee.
        
        Check-in is only allowed once per day. If the employee has already
        checked in today, subsequent check-in attempts will be rejected.
        
        Args:
            name: Employee name (from face recognition)
        
        Returns:
            Tuple of (success: bool, message: str)
        """
        employee_id = self.get_employee_id(name)
        if not employee_id:
            return False, f"Employee '{name}' not found in Odoo"
        
        try:
            current_state = self.get_employee_attendance_state(employee_id)
            
            if current_state == "checked_in":
                logger.info(f"{name} is already checked in")
                return False, f"{name} is already checked in"
            
            # Check if employee already checked in today (one check-in per day)
            today = datetime.now().strftime('%Y-%m-%d')
            today_attendance_ids = self._execute(
                'hr.attendance',
                'search',
                [
                    ['employee_id', '=', employee_id],
                    ['check_in', '>=', f'{today} 00:00:00'],
                    ['check_in', '<=', f'{today} 23:59:59']
                ],
                limit=1
            )
            
            if today_attendance_ids:
                logger.info(f"{name} has already checked in today")
                return False, f"{name} has already checked in today"
            
            # Create a new attendance record with check_in time (UTC for Odoo)
            utc_now = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
            attendance_id = self._execute(
                'hr.attendance',
                'create',
                [{
                    'employee_id': employee_id,
                    'check_in': utc_now
                }]
            )
            
            logger.info(f"Odoo: Check-in recorded for {name} (Attendance ID: {attendance_id})")
            return True, f"Check-in recorded for {name}"
            
        except Exception as e:
            logger.error(f"Check-in failed for {name}: {e}")
            return False, f"Error: {str(e)}"
    
    def check_out(self, name: str) -> Tuple[bool, str]:
        """
        Check out an employee.
        
        Args:
            name: Employee name (from face recognition)
        
        Returns:
            Tuple of (success: bool, message: str)
        """
        employee_id = self.get_employee_id(name)
        if not employee_id:
            return False, f"Employee '{name}' not found in Odoo"
        
        try:
            # Find the open attendance record (no check_out time)
            attendance_ids = self._execute(
                'hr.attendance',
                'search',
                [
                    ['employee_id', '=', employee_id],
                    ['check_out', '=', False]
                ],
                limit=1,
                order='check_in desc'
            )
            
            if not attendance_ids:
                logger.warning(f"{name} has no open check-in to close")
                return False, f"{name} is not checked in"
            
            attendance_id = attendance_ids[0]
            
            # Update the attendance record with check_out time (UTC for Odoo)
            utc_now = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')
            self._execute(
                'hr.attendance',
                'write',
                [attendance_id],
                {'check_out': utc_now}
            )
            
            logger.info(f"Odoo: Check-out recorded for {name} (Attendance ID: {attendance_id})")
            return True, f"Check-out recorded for {name}"
            
        except Exception as e:
            logger.error(f"Check-out failed for {name}: {e}")
            return False, f"Error: {str(e)}"
    
    def get_today_attendance(self, name: str) -> Optional[Dict]:
        """
        Get today's attendance records for an employee.
        
        Args:
            name: Employee name
        
        Returns:
            Dictionary with attendance info or None
        """
        employee_id = self.get_employee_id(name)
        if not employee_id:
            return None
        
        try:
            today = datetime.now().strftime('%Y-%m-%d')
            attendance_ids = self._execute(
                'hr.attendance',
                'search',
                [
                    ['employee_id', '=', employee_id],
                    ['check_in', '>=', f'{today} 00:00:00'],
                    ['check_in', '<=', f'{today} 23:59:59']
                ]
            )
            
            attendances = []
            if attendance_ids:
                attendances = self._execute(
                    'hr.attendance',
                    'read',
                    attendance_ids
                )
            
            return {
                'employee': name,
                'employee_id': employee_id,
                'records': attendances
            }
            
        except Exception as e:
            logger.error(f"Error fetching attendance for {name}: {e}")
            return None


# Convenience function for quick testing
def test_connection(url: str, db: str, username: str, password: str) -> bool:
    """
    Test connection to Odoo.
    
    Args:
        url: Odoo URL
        db: Database name
        username: Username
        password: Password or API key
    
    Returns:
        True if connection successful
    """
    client = OdooAttendanceClient(url, db, username, password)
    return client.authenticate()


if __name__ == "__main__":
    # Load credentials from odoo_config.py
    try:
        from odoo_config import (
            ODOO_URL, ODOO_DATABASE, ODOO_USERNAME, ODOO_API_KEY,
            EMPLOYEE_MAPPING
        )
    except ImportError:
        print("ERROR: odoo_config.py not found!")
        print("Please copy odoo_config.example.py to odoo_config.py and update with your credentials.")
        exit(1)
    
    print("=" * 50)
    print("Odoo Attendance API Client Test")
    print("=" * 50)
    
    print(f"\nConnecting to: {ODOO_URL}")
    print(f"Database: {ODOO_DATABASE}")
    print(f"User: {ODOO_USERNAME}")
    
    client = OdooAttendanceClient(
        url=ODOO_URL,
        db=ODOO_DATABASE,
        username=ODOO_USERNAME,
        password=ODOO_API_KEY,
        employee_mapping=EMPLOYEE_MAPPING
    )
    
    if client.authenticate():
        print("\nConnection successful!")
        
        # Test employee lookup - use first name from mapping, or default
        if EMPLOYEE_MAPPING:
            test_name = list(EMPLOYEE_MAPPING.keys())[0]
        else:
            test_name = "Буянцоож"  # Default test name
        
        print(f"\nLooking up employee: {test_name}")
        emp_id = client.get_employee_id(test_name)
        
        if emp_id:
            print(f"  Found: ID = {emp_id}")
            
            # Get attendance state
            state = client.get_employee_attendance_state(emp_id)
            print(f"  Current state: {state}")
            
            # Get today's attendance
            today_att = client.get_today_attendance(test_name)
            if today_att:
                print(f"  Today's records: {len(today_att['records'])} entries")
        else:
            print(f"  Employee not found")
    else:
        print("\nConnection failed!")
        print("\nTroubleshooting:")
        print("  1. Check your Odoo URL (include https://)")
        print("  2. Verify database name")
        print("  3. Use API key instead of password (Settings > Users > API Keys)")
        print("  4. Ensure your user has access to HR Attendance module")
