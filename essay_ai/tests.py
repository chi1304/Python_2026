from django.contrib.auth.models import User
from django.test import TestCase
from django.urls import reverse

from .models import Essay


class ProfileViewTests(TestCase):
	def setUp(self):
		self.user = User.objects.create_user(
			username='student01',
			email='student01@example.com',
			password='StrongPass123'
		)

	def test_profile_requires_login(self):
		response = self.client.get(reverse('profile'))
		self.assertEqual(response.status_code, 302)
		self.assertIn(reverse('login'), response.url)

	def test_profile_shows_user_statistics(self):
		Essay.objects.create(
			user=self.user,
			student_name='Student 01',
			file='essays/sample.txt',
			category='Cong_nghe',
			score=8.5,
		)
		self.client.login(username='student01', password='StrongPass123')

		response = self.client.get(reverse('profile'))

		self.assertEqual(response.status_code, 200)
		self.assertContains(response, 'student01')
		self.assertContains(response, 'student01@example.com')
		self.assertContains(response, '8,5')


class AuthFeedbackTests(TestCase):
	def setUp(self):
		self.user = User.objects.create_user(
			username='student02',
			email='student02@example.com',
			password='StrongPass123'
		)

	def test_login_shows_error_for_invalid_credentials(self):
		response = self.client.post(
			reverse('login'),
			{'username': 'student02', 'password': 'wrong-password'}
		)

		self.assertEqual(response.status_code, 200)
		self.assertContains(response, 'Tên đăng nhập hoặc mật khẩu không đúng')
		self.assertContains(response, 'student02')

	def test_register_shows_validation_error(self):
		response = self.client.post(
			reverse('register'),
			{
				'username': 'student03',
				'email': 'student03@example.com',
				'password1': 'StrongPass123',
				'password2': 'DifferentPass123',
			}
		)

		self.assertEqual(response.status_code, 200)
		self.assertContains(response, 'Mật khẩu xác nhận không khớp')
